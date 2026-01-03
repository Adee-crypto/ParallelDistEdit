# -------------------------------
# Compiler and flags
# -------------------------------
CC = gcc
CFLAGS = -O3 -Wall -Wextra -march=native -mavx2 -pthread
LDFLAGS = -pthread

# -------------------------------
# Sources and objects
# -------------------------------
SRC = edit_distance.c
HDR = edit_distance.h

TEST_SRC = test_edit_distance.c
BENCH_SRC = main.c

TEST_BIN = test_edit_distance
BENCH_BIN = benchmark

OBJ = edit_distance.o

# -------------------------------
# Default rule
# -------------------------------
all: $(TEST_BIN) $(BENCH_BIN)

# -------------------------------
# Object file
# -------------------------------
edit_distance.o: edit_distance.c $(HDR)
	$(CC) $(CFLAGS) -c edit_distance.c -o edit_distance.o

# -------------------------------
# Build test binary
# -------------------------------
$(TEST_BIN): $(TEST_SRC) edit_distance.o
	$(CC) $(CFLAGS) $(TEST_SRC) edit_distance.o -o $(TEST_BIN) $(LDFLAGS)

# -------------------------------
# Build benchmark binary
# -------------------------------
$(BENCH_BIN): $(BENCH_SRC) edit_distance.o
	$(CC) $(CFLAGS) $(BENCH_SRC) edit_distance.o -o $(BENCH_BIN) $(LDFLAGS)

# -------------------------------
# Clean
# -------------------------------
clean:
	rm -f *.o $(TEST_BIN) $(BENCH_BIN)

# -------------------------------
# Convenience targets
# -------------------------------
test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)
