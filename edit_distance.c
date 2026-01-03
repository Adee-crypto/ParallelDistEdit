#include "edit_distance.h"
#include <pthread.h>
#include <immintrin.h> // SIMD/AVX2 support
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define TILE_SIZE 256       // Tune experimentally
#define VEC_SIZE 8          // __m256i 32 bit
#define NUM_THREADS 8       

// ------------------------------
// Task definition
// ------------------------------
typedef struct {
    size_t wave;        // Wavefront index (i-index, corresponds to row and strA character)
    size_t start;       // Start index in this wave (j-index)
    size_t end;         // End index in this wave (j-index)
} TileTask;

// ------------------------------
// Thread pool structures
// ------------------------------
typedef struct {
    TileTask *tasks;
    size_t task_count;
    size_t task_index;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int active_threads;
    int wave_completed;
} TaskQueue;

typedef struct {
    const char *strA;
    const char *strB;
    size_t len;
    int *prevWave;
    int *currWave;
    TaskQueue *queue;
} WorkerArgs;

// Helper function to extract a single int from a vector (For checking)
static inline int get_val_from_m256i(__m256i v, int index) {
    int arr[VEC_SIZE];
    _mm256_storeu_si256((__m256i*)arr, v);
    return arr[index];
}

// ------------------------------
// SIMD computation for a tile (using AVX2)
// This uses a "diagonal-peeling" approach to resolve the horizontal dependency
static void compute_tile_avx2(const char *strA, const char *strB,
                              int *prev, int *curr,
                              size_t wave_idx, 
                              size_t start, size_t end)
{
    // i-index: strA character index
    const char strA_char = strA[wave_idx - 1]; 
    const __m256i ones = _mm256_set1_epi32(1);

    // Cost vector, initialized with 1 (mismatch)
    __m256i v_cost = _mm256_set1_epi32(1); 

    for (size_t j = start; j < end; j += VEC_SIZE) { 
        size_t block_size = (end - j >= VEC_SIZE) ? VEC_SIZE : end - j;

        // 1. Scalar fallback for the tail block
        if (block_size < VEC_SIZE) {
             for (size_t k = 0; k < block_size; k++) {
                size_t curr_j = j + k;
                size_t strB_idx = curr_j - 1;
                int sub_cost = (strA_char == strB[strB_idx]) ? 0 : 1;

                int diag_val = prev[curr_j - 1];
                int up_val = prev[curr_j];
                int left_val = curr[curr_j - 1];

                int min_val = diag_val + sub_cost;
                if (up_val + 1 < min_val) min_val = up_val + 1;
                if (left_val + 1 < min_val) min_val = left_val + 1;
                curr[curr_j] = min_val;
             }
             continue;
        }

        // SIMD

        // 2. Pre-calculate the Match/Mismatch Cost Vector
        // Load strB characters for the block j to j+7
        __m256i v_strB_chars = _mm256_loadu_si256((__m256i*)&strB[j - 1]);
        
        
        __m256i v_strA_char = _mm256_set1_epi8(strA_char);

        // Compare: (strA_char == strB[j-1..j+6]) -> creates a vector of 0xFF (match) or 0x00 (mismatch)
        __m256i v_cmp_mask = _mm256_cmpeq_epi8(v_strA_char, v_strB_chars);

        // Compress the comparison mask from bytes to 32-bit integers
        // This takes the high bit of each byte and packs them into the lower 32 bits of the result.
        // We only care about the first 8 bytes.
        unsigned int mask = _mm256_movemask_epi8(v_cmp_mask); 
        
        // Loop over the 8 elements in the vector to set 0 or 1 cost
        // We cannot easily set the cost vector with a single intrinsic due to the data types.
        int cost_arr[VEC_SIZE];
        for (int k = 0; k < VEC_SIZE; k++) {
            // Check if the k-th bit of the mask is set (i.e., match)
            cost_arr[k] = (mask >> k) & 1 ? 0 : 1; 
        }
        v_cost = _mm256_loadu_si256((__m256i*)cost_arr);


        // 3. Load input cost vectors (prev[j-1..j+6], prev[j..j+7], curr[j-1..j+6])
        __m256i v_diag = _mm256_loadu_si256((__m256i*)&prev[j-1]); // D[i-1, j-1]
        __m256i v_up   = _mm256_loadu_si256((__m256i*)&prev[j]);   // D[i-1, j]
        __m256i v_left = _mm256_loadu_si256((__m256i*)&curr[j-1]); // D[i, j-1] (Partial/Old)

        // 4. Compute Substitution and Deletion vectors
        __m256i v_subst = _mm256_add_epi32(v_diag, v_cost);   // Diagonal + Cost
        __m256i v_del   = _mm256_add_epi32(v_up, ones);       // Up + 1 (Deletion)
        
        // Min of Substitution and Deletion
        __m256i v_min_no_insert = _mm256_min_epi32(v_subst, v_del);

      // 5. Peeling/Sequential Fix for Insertion Dependency
        // The problem: To calculate D[i, j+1], we need D[i, j].
        // We cannot do the final step fully in parallel because of this dependency!
        
        // This process is called **Peeling**. It's our workaround:
        // 1. We use the super-fast SIMD unit to calculate the UP (Deletion) and DIAGONAL (Substitution) costs for all 8 cells in parallel.
        // 2. We then check each cell sequentially (one by one) to see if the LEFT (Insertion) cost gives a lower result.
        // 3. For the first cell in the block, we use the correct, final result from the cell just outside the block (curr[j-1]).
        // 4. For every subsequent cell (k=1 through 7), we use the final result of the cell we **just calculated** in the previous step (k-1) as the LEFT dependency.
        // This ensures the dependency chain D[i, j] -> D[i, j+1] -> D[i, j+2] is respected and the results are mathematically correct.
        
        // Extract the D[i, j-1] needed for the first vector element (already calculated correctly)
        int left_dep = curr[j - 1]; // This is the correct value D[i, j-1]
        
        // Iterate sequentially over the 8 elements, updating the 'left' dependency
        for (int k = 0; k < VEC_SIZE; k++) {
            // Get the partial result V_min(subst, del) for this element
            int min_no_insert_val = get_val_from_m256i(v_min_no_insert, k);

            // Left value from the previous DP cell (which is the final result V[k-1])
            int left_plus_one = left_dep + 1;
            
            // Final calculation: min(min_no_insert_val, left_plus_one)
            int result_val = (min_no_insert_val < left_plus_one) ? min_no_insert_val : left_plus_one;
            
            // Store the result
            curr[j + k] = result_val;
            
            // Update the dependency for the next element (k+1)
            left_dep = result_val;
        }
    }
}


// Worker thread function

static void *worker_thread(void *arg)
{
    WorkerArgs *wargs = (WorkerArgs*)arg;
    TaskQueue *queue = wargs->queue;

    while (1) {
        pthread_mutex_lock(&queue->mutex);

        // Wait for available task
        while (queue->task_index >= queue->task_count && !queue->wave_completed) {
            pthread_cond_wait(&queue->cond, &queue->mutex);
        }

        if (queue->task_index >= queue->task_count && queue->wave_completed)
        {
            pthread_mutex_unlock(&queue->mutex);
            break; // No more tasks
        }

        TileTask task = queue->tasks[queue->task_index++];
        pthread_mutex_unlock(&queue->mutex);

        // Compute tile with SIMD
        compute_tile_avx2(wargs->strA, wargs->strB,
                          wargs->prevWave, wargs->currWave,
                          task.wave, 
                          task.start, task.end);
    }
    return NULL;
}


// Parallel wavefront edit distance

int cse2421_edit_distance(const char *str1, const char *str2, size_t len)
{
    if (len == 0) return 0;

    // Allocate space for len + 1 indices (0 to len)
    // Must be 32-byte aligned for AVX2 loads/stores
    int *prevWave = (int*)aligned_alloc(32, (len + 1) * sizeof(int));
    int *currWave = (int*)aligned_alloc(32, (len + 1) * sizeof(int));

    if (!prevWave || !currWave) {
        perror("Failed to allocate memory");
        free(prevWave);
        free(currWave);
        return -1; 
    }

    // Initialization for the first row (i=0)
    for (size_t j = 0; j <= len; j++) {
        prevWave[j] = j;
    }
    
    pthread_t threads[NUM_THREADS];
    WorkerArgs wargs[NUM_THREADS];

    TaskQueue queue;
    queue.tasks = NULL;
    queue.task_count = 0;
    queue.task_index = 0;
    queue.wave_completed = 0;
    pthread_mutex_init(&queue.mutex, NULL);
    pthread_cond_init(&queue.cond, NULL);

    // Launch worker threads
    for (int t = 0; t < NUM_THREADS; t++) {
        wargs[t].strA = str1;
        wargs[t].strB = str2;
        wargs[t].len = len;
        // Pointers are updated 
        wargs[t].prevWave = prevWave; 
        wargs[t].currWave = currWave;
        wargs[t].queue = &queue;
        pthread_create(&threads[t], NULL, worker_thread, &wargs[t]);
    }

    // Wavefront computation (i=1 to i=len)
    for (size_t wave = 1; wave <= len; wave++) {
        // Set the initialization value for the current wave's first element: D[i, 0] = i
        currWave[0] = wave;

        size_t num_tiles = (len + TILE_SIZE - 1) / TILE_SIZE;

        TileTask *tasks = (TileTask*)malloc(sizeof(TileTask) * num_tiles);
        if (!tasks) { /* handle error */ return -1; }

        for (size_t t = 0; t < num_tiles; t++) {
            tasks[t].wave = wave; 
            tasks[t].start = t * TILE_SIZE + 1; // Start at j=1
            tasks[t].end = (t + 1) * TILE_SIZE + 1;
            if (tasks[t].end > len + 1) tasks[t].end = len + 1;
        }

        // Distribute tasks
        pthread_mutex_lock(&queue.mutex);
        queue.tasks = tasks;
        queue.task_count = num_tiles;
        queue.task_index = 0;
        queue.wave_completed = 0;
        pthread_cond_broadcast(&queue.cond); 
        pthread_mutex_unlock(&queue.mutex);

        // Wait until all tasks are finished
        int finished = 0;
        while (!finished) {
            pthread_mutex_lock(&queue.mutex);
            finished = (queue.task_index >= queue.task_count);
            pthread_mutex_unlock(&queue.mutex);
        }

        // Swap wavefronts
        int *tmp = prevWave;
        prevWave = currWave;
        currWave = tmp;

        free(tasks);
    }

    // threads to exit
    pthread_mutex_lock(&queue.mutex);
    queue.wave_completed = 1;
    pthread_cond_broadcast(&queue.cond);
    pthread_mutex_unlock(&queue.mutex);


    for (int t = 0; t < NUM_THREADS; t++) pthread_join(threads[t], NULL);

    int result = prevWave[len];

    // Clean up
    free(prevWave);
    free(currWave);
    pthread_mutex_destroy(&queue.mutex);
    pthread_cond_destroy(&queue.cond);

    return result;
}