#include "edit_distance.h"
#include <stdio.h>
#include <string.h>

#define TEST(a, b, expected)  do { \
    int d = cse2421_edit_distance(a, b, strlen(a)); \
    printf("Test %s vs %s => %d (expected %d)\n", a, b, d, expected); \
} while(0)

int main() {
    TEST("execution", "intention", 8);
    TEST("a", "a", 0);
    TEST("abc", "xyz", 3);
    return 0;
}
