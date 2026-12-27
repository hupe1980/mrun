//! Keep this test in its own process. Nuvec's GPU allocator limit is process-wide.
#![cfg(feature = "engine")]
use mrun_engine::{
    state::LayerKv,
    tensor::{self, Array, memory},
};
use nuvec::{Device, with_stream};

struct RestoreLimit(u64);
impl Drop for RestoreLimit {
    fn drop(&mut self) {
        memory::set_memory_limit(self.0);
    }
}

#[test]
fn failed_upload_and_cache_allocation_release_their_budget() {
    if !tensor::gpu_available() {
        return;
    }
    // On a Mac, CPU arrays come from the same allocator; with CUDA they are plain host memory.
    let cpu = nuvec::metal::device_info().map(|_| Device::cpu());
    for device in cpu.into_iter().chain([nuvec::default_device()]) {
        with_stream(device, || {
            memory::clear_cache();
            let baseline = memory::active_allocated();
            let data = vec![1.; 65536];
            {
                let _guard = RestoreLimit(memory::set_memory_limit(baseline + 65536));
                let error = Array::try_from_f32(&data, &[65536]).unwrap_err();
                assert!(
                    error.0.contains("reduce the allocation"),
                    "{device:?} {error}"
                );
                assert!(LayerKv::zeroed(8, 128, 64, tensor::Dtype::Float32).is_err());
                assert_eq!(memory::active_allocated(), baseline);
            }
            let input = Array::try_from_f32(&data, &[1, 8, 64, 128]).unwrap();
            let mut cache = LayerKv::zeroed(8, 128, 64, tensor::Dtype::Float32).unwrap();
            let (k, v) = cache.update(&input, &input, 0).unwrap();
            assert_eq!(k.to_vec_f32().unwrap(), data);
            assert_eq!(v.to_vec_f32().unwrap(), data);
        });
    }
}
