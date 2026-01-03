#include "edit_distance.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main()
{
    size_t len = 100000;  // 1 million

    char *strA = malloc(len + 1);
    char *strB = malloc(len + 1);

    // Random test strings
    for (size_t i = 0; i < len; i++) {
        strA[i] = 'a' + (rand() % 26);
        strB[i] = 'a' + (rand() % 26);
    }
    strA[len] = '\0';
    strB[len] = '\0';

    printf("Benchmarking...\n");

    clock_t start = clock();
    int dist = cse2421_edit_distance(strA, strB, len);
    clock_t end = clock();

    printf("Edit distance: %d\n", dist);
    printf("Time: %.2f seconds\n", (double)(end - start) / CLOCKS_PER_SEC);

    free(strA);
    free(strB);
    return 0;
}
