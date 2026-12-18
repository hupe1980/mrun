//! Engine side of mrun: the primitive [`Engine`] contract, model identity, the memory budget and
//! the family registry.
//!
//! The nuvec engine and its tensor layer (`tensor`) are behind the `engine` feature.

pub mod budget;
pub mod calibration;
pub mod engine;
pub mod identity;
pub mod ledger;
#[cfg(feature = "engine")]
pub mod load;
pub mod models;
#[cfg(feature = "engine")]
pub mod nuvec_engine;
#[cfg(feature = "engine")]
pub mod sample;
#[cfg(feature = "engine")]
pub mod state;
pub mod sysmem;
#[cfg(feature = "engine")]
pub mod tensor;
#[cfg(all(feature = "engine", feature = "test-support"))]
pub mod testing;

pub use engine::{
    ALIGN, BACKEND, Binding, CHUNK_ALIGN, CancelToken, Checkpoint, CheckpointId, ChunkProgress,
    Drafter, Engine, EngineError, GROWTH, ImageSpan, LAYER_TIME_BOUND_MS, LayerKind,
    MAX_IMAGE_TOKENS, MAX_LANES, MIN_IMAGE_TOKENS, MIN_LANE_TOKENS, MemoryBudget, ModelInfo,
    Numerics, Pick, Pixels, Sampling, Segment, SegmentId, Step, TimeLen, TokenMask, Verification,
    Vision, align, chunk_len, grown_capacity, verify_serially,
};
#[cfg(feature = "engine")]
pub use models::Part;
pub use models::SyntaxId;
pub use models::{Pos, Run};
#[cfg(feature = "engine")]
pub use nuvec_engine::{FailPoint, LoadOptions, NuvecEngine, NuvecLoadError};
#[cfg(feature = "engine")]
pub use tensor::Pipe;
