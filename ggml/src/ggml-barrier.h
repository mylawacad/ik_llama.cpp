#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_BARRIER_SIZE 256

void ggml_barrier_init(void * barrier, size_t num_threads, int batch_size);

// as ggml_barrier_init, with the group size given (0 = chosen as in ggml_barrier_init);
// threads with tid in [g*group_size, (g+1)*group_size) form group g
void ggml_barrier_init_groups(void * barrier, size_t num_threads, int batch_size, size_t group_size);

void ggml_barrier_destroy(void * barrier);

void ggml_barrier_arrive_and_wait(void * barrier, size_t tid);

#ifdef __cplusplus
}
#endif
