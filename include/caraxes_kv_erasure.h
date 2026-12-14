/* Public C-ABI GPU interface header. */
#ifndef CARAXES_KV_ERASURE_H
#define CARAXES_KV_ERASURE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct caraxes_kv_ctx caraxes_kv_ctx_t;

typedef enum {
    CARAXES_KV_OK = 0,
    CARAXES_KV_ERR_INVALID_ARG = -1,
    CARAXES_KV_ERR_TOO_MANY_ERASURES = -2,
    CARAXES_KV_ERR_CUDA_LAUNCH = -3,
    CARAXES_KV_ERR_LICENSE = -4,
    CARAXES_KV_ERR_UNCORRECTABLE_SDC = -5
} caraxes_kv_status_t;

/* Device-memory tensor descriptor (zero torch.cat copy required). */
typedef struct {
    void *ptr;          /* Device pointer to tensor payload */
    uint64_t byte_len;  /* Payload length in bytes */
} caraxes_tensor_desc_t;

caraxes_kv_status_t caraxes_kv_create(
    int32_t device_id,
    uint32_t data_shards,
    uint32_t parity_shards,
    caraxes_kv_ctx_t **out_ctx
);
void caraxes_kv_destroy(caraxes_kv_ctx_t *ctx);

/*
 * Zero-copy gather-encode across arbitrary separately-allocated GPU KV / recurrent state tensors.
 * `d_tensor_table` resides in device memory; `h_parity_shards` is a host array of `parity_shards`
 * device pointers. Writes parity shards directly without intermediate contiguous packing.
 */
caraxes_kv_status_t caraxes_kv_encode_gather(
    caraxes_kv_ctx_t *ctx,
    const caraxes_tensor_desc_t *d_tensor_table,
    uint32_t num_tensors,
    void *const *h_parity_shards,
    void *cuda_stream
);

/*
 * Exact bit-for-bit in-VRAM reconstruction of up to `parity_shards` known erased shards.
 * `h_all_shards` is a host array of `data_shards + parity_shards` device pointers;
 * `h_missing_indices` is a host array of `num_missing` erased shard indices.
 */
caraxes_kv_status_t caraxes_kv_heal_shards(
    caraxes_kv_ctx_t *ctx,
    void *const *h_all_shards,
    const uint32_t *h_missing_indices,
    uint32_t num_missing,
    uint64_t shard_bytes,
    void *cuda_stream
);

/*
 * Blind 1- and 2-shard silent data corruption (SDC) scrubber over co-located data + parity shards.
 * `h_all_shards` is a host array of device pointers; `out_healed_count` is a host output pointer.
 * Returns CARAXES_KV_ERR_UNCORRECTABLE_SDC (-5) when >= 3 shards are corrupted simultaneously.
 */
caraxes_kv_status_t caraxes_kv_scrub_shards(
    caraxes_kv_ctx_t *ctx,
    void *const *h_all_shards,
    uint64_t shard_bytes,
    uint32_t *out_healed_count,
    void *cuda_stream
);

#ifdef __cplusplus
}
#endif

#endif /* CARAXES_KV_ERASURE_H */
