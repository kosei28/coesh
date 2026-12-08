//! Thin, safe Rust wrapper over Apple Metal 4.0 compute APIs via `objc2-metal`.

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLDispatchType,
    MTLFunctionConstantValues, MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceOptions,
    MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

const KERNEL_SOURCE: &str = include_str!("kernels.metal");

/// A Metal GPU buffer, optionally backed by a zero-copy page-aligned `mmap`.
/// Field drop order is critical: `raw` is released BEFORE `_backing` is unmapped.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    _backing: Option<Mmap>,
}

// Apple Metal buffers (`MTLBuffer`) are safe to move between threads when synchronized by our mutex.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Raw mutable pointer to shared CPU/GPU memory (`StorageModeShared`).
    #[inline]
    pub fn contents_ptr(&self) -> *mut c_void {
        self.raw.contents().as_ptr()
    }

    /// View shared buffer contents as a typed slice.
    /// Safety: caller must ensure the GPU is not concurrently mutating the range and alignment holds.
    #[inline]
    pub unsafe fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        debug_assert!(count * std::mem::size_of::<T>() <= self.len);
        unsafe { std::slice::from_raw_parts(self.contents_ptr().cast::<T>(), count) }
    }

    /// View shared buffer contents as a mutable typed slice.
    /// Safety: caller must ensure the GPU is not concurrently accessing the range and alignment holds.
    #[inline]
    pub unsafe fn as_mut_slice<T: Copy>(&self, count: usize) -> &mut [T] {
        debug_assert!(count * std::mem::size_of::<T>() <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.contents_ptr().cast::<T>(), count) }
    }
}

/// Cached `MTLComputePipelineState` handle.
#[derive(Clone)]
pub struct MetalPipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

unsafe impl Send for MetalPipeline {}
unsafe impl Sync for MetalPipeline {}

impl MetalPipeline {
    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }
}

/// Active `MTLCommandBuffer` wrapper.
pub struct MetalCommandBuffer {
    raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

unsafe impl Send for MetalCommandBuffer {}

impl MetalCommandBuffer {
    pub fn compute_encoder(&self) -> Result<MetalComputeEncoder> {
        let enc = self
            .raw
            .computeCommandEncoder()
            .context("Failed to create MTLComputeCommandEncoder")?;
        Ok(MetalComputeEncoder { raw: enc })
    }

    pub fn concurrent_compute_encoder(&self) -> Result<MetalComputeEncoder> {
        let enc = self
            .raw
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("Failed to create concurrent MTLComputeCommandEncoder")?;
        Ok(MetalComputeEncoder { raw: enc })
    }

    pub fn commit(&self) {
        self.raw.commit();
    }

    pub fn wait_until_completed(&self) -> Result<()> {
        self.raw.waitUntilCompleted();
        if let Some(err) = self.raw.error() {
            bail!("Metal GPU command buffer failed: {err:?}");
        }
        Ok(())
    }

    pub fn gpu_elapsed_ms(&self) -> f64 {
        let start = self.raw.GPUStartTime();
        let end = self.raw.GPUEndTime();
        if end >= start && start > 0.0 {
            (end - start) * 1000.0
        } else {
            0.0
        }
    }
}

/// Active `MTLComputeCommandEncoder` wrapper.
pub struct MetalComputeEncoder {
    raw: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl MetalComputeEncoder {
    #[inline]
    pub fn set_pipeline(&self, pipeline: &MetalPipeline) {
        self.raw.setComputePipelineState(pipeline.raw());
    }

    #[inline]
    pub fn set_buffer(&self, buffer: &MetalBuffer, offset: usize, index: usize) {
        unsafe {
            self.raw
                .setBuffer_offset_atIndex(Some(buffer.raw()), offset, index);
        }
    }

    #[inline]
    pub fn set_bytes<T: Copy>(&self, value: &T, index: usize) {
        let ptr = NonNull::from(value).cast::<c_void>();
        unsafe {
            self.raw
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    #[inline]
    pub fn dispatch_threadgroups(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        self.raw.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
    }

    #[inline]
    pub fn dispatch_threads(&self, threads: (usize, usize, usize), tg: (usize, usize, usize)) {
        self.raw.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: threads.0,
                height: threads.1,
                depth: threads.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
    }

    #[inline]
    pub fn memory_barrier_buffers(&self) {
        self.raw.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    #[inline]
    pub fn end_encoding(self) {
        self.raw.endEncoding();
    }
}

/// Core Metal 4.0 device, command queue, compiled shader library, and pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: HashMap<String, MetalPipeline>,
}

unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    pub fn new() -> Result<Self> {
        Self::with_source(KERNEL_SOURCE)
    }

    pub fn with_source(source: &str) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice()
            .context("No Apple Metal GPU device available")?;
        let queue = device
            .newCommandQueue()
            .context("Failed to create Metal command queue")?;

        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        opts.setMathMode(MTLMathMode::Fast);

        let src = NSString::from_str(source);
        let library = device
            .newLibraryWithSource_options_error(&src, Some(&opts))
            .map_err(|e| anyhow::anyhow!("Failed to compile Metal 4.0 kernels: {e:?}"))?;

        Ok(Self {
            device,
            queue,
            library,
            pipelines: HashMap::new(),
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn command_buffer(&self) -> Result<MetalCommandBuffer> {
        let raw = self
            .queue
            .commandBuffer()
            .context("Failed to allocate MTLCommandBuffer")?;
        Ok(MetalCommandBuffer { raw })
    }

    /// Allocate a `StorageModeShared` Metal buffer of at least 16 bytes.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer> {
        let len = byte_len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("Failed to allocate shared Metal buffer ({len} bytes)"))?;
        Ok(MetalBuffer {
            raw,
            len,
            _backing: None,
        })
    }

    /// Allocate a GPU-only `StorageModePrivate` Metal buffer (enables hardware compression,
    /// avoids CPU cache coherency overhead).
    pub fn alloc_private_buffer(&self, byte_len: usize) -> Result<MetalBuffer> {
        let len = byte_len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
            .with_context(|| format!("Failed to allocate private Metal buffer ({len} bytes)"))?;
        Ok(MetalBuffer {
            raw,
            len,
            _backing: None,
        })
    }

    /// Allocate a `StorageModeShared` Metal buffer initialized with `data`.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        let byte_len = std::mem::size_of_val(data).max(16);
        let buf = self.alloc_buffer(byte_len)?;
        if !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    buf.contents_ptr().cast::<u8>(),
                    std::mem::size_of_val(data),
                );
            }
        }
        Ok(buf)
    }

    /// Wrap a page-aligned read-only `Mmap` directly as a zero-copy GPU buffer.
    pub fn wrap_mmap_nocopy(&self, mmap: Mmap) -> Result<MetalBuffer> {
        let len = mmap.len();
        let ptr = NonNull::new(mmap.as_ptr() as *mut c_void)
            .context("Empty mmap cannot be wrapped in a Metal buffer")?;
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .with_context(|| format!("newBufferWithBytesNoCopy failed ({len} bytes)"))?;
        Ok(MetalBuffer {
            raw,
            len,
            _backing: Some(mmap),
        })
    }

    /// Compile (or retrieve cached) compute pipeline specialized with function constants.
    pub fn pipeline(
        &mut self,
        name: &str,
        ints: &[(usize, i32)],
        bools: &[(usize, bool)],
    ) -> Result<MetalPipeline> {
        let mut key = String::with_capacity(name.len() + 24);
        key.push_str(name);
        for &(idx, v) in ints {
            key.push_str(&format!("|i{idx}={v}"));
        }
        for &(idx, v) in bools {
            key.push_str(&format!("|b{idx}={}", if v { 1 } else { 0 }));
        }
        if let Some(existing) = self.pipelines.get(&key) {
            return Ok(existing.clone());
        }

        let ns_name = NSString::from_str(name);
        let func = if ints.is_empty() && bools.is_empty() {
            self.library
                .newFunctionWithName(&ns_name)
                .with_context(|| format!("Metal kernel function '{name}' not found"))?
        } else {
            let fcv = MTLFunctionConstantValues::new();
            for &(idx, v) in ints {
                let ptr = NonNull::from(&v).cast::<c_void>();
                unsafe {
                    fcv.setConstantValue_type_atIndex(ptr, MTLDataType::Int, idx);
                }
            }
            for &(idx, v) in bools {
                let ptr = NonNull::from(&v).cast::<c_void>();
                unsafe {
                    fcv.setConstantValue_type_atIndex(ptr, MTLDataType::Bool, idx);
                }
            }
            self.library
                .newFunctionWithName_constantValues_error(&ns_name, &fcv)
                .map_err(|e| {
                    anyhow::anyhow!("Failed to specialize Metal function '{key}': {e:?}")
                })?
        };

        let raw = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| {
                anyhow::anyhow!("Failed to create compute pipeline state for '{key}': {e:?}")
            })?;
        let pipe = MetalPipeline { raw };
        self.pipelines.insert(key, pipe.clone());
        Ok(pipe)
    }
}
