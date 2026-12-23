//! Decoded pictures on their way out of the output callbacks: copied
//! into a [`VideoFrame`], or left in their `CVPixelBuffer` as a
//! [`Frame::Surface`] when the consumer asked for that.
//!
//! VideoToolbox lends the buffer for the duration of the callback. One
//! `CFRetain` keeps it: the session takes buffers from a pool, which
//! hands this one out again only after the matching `CFRelease`, made
//! when the last clone of the surface is dropped. The surface may
//! outlive the session and the decoder.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use oxideav_core::{
    CodecParameters, Error, Frame, ObjectRef, PixelFormat, Result, SurfaceFrame, SurfaceHandle,
    SurfaceKind, VideoFrame, VideoSurface,
};

use crate::pixbuf;
use crate::sys::{self, K_CV_PIXEL_BUFFER_LOCK_FLAGS_READ_ONLY};

/// Whether a decoder built from `params` was asked for pixel buffers.
pub fn asked_for(params: &CodecParameters) -> bool {
    params
        .accepted_surfaces
        .contains(&SurfaceKind::CvPixelBuffer)
}

/// Whether a session producing `fourcc` buffers for frames labelled
/// `label` can hand the buffers themselves over: the system can make
/// them `IOSurface`-backed, and no re-sampling stands between the two
/// layouts (4:1:1 and 4:4:0 are derived from 4:4:4 in software).
pub fn can_hand_over(vt: &sys::Vtable, fourcc: u32, label: PixelFormat) -> bool {
    vt.cv_surfaces.is_some()
        && pixbuf::label_for_fourcc(fourcc).is_some_and(|n| pixbuf::same_layout(n, label))
}

/// The session's `destinationImageBufferAttributes`: the pixel format,
/// and with `surfaces` buffers Metal can wrap. The caller releases it.
///
/// # Safety
/// As for [`sys::cf_dict`].
pub unsafe fn destination_attributes(
    vt: &sys::Vtable,
    fourcc: u32,
    surfaces: bool,
) -> sys::CFDictionaryRef {
    unsafe {
        // Keyed by the framework's own `kCVPixelBuffer…Key` constants (a
        // CFString built from the symbol's *name* never matches and the
        // request is silently ignored).
        let format = sys::cf_number_i32(vt, fourcc as i32) as sys::CFTypeRef;
        let mut entries = vec![(vt.cv_pixel_format_type_key, format)];
        let mut owned = vec![format];
        if let Some(cv) = vt.cv_surfaces.as_ref().filter(|_| surfaces) {
            // An empty dictionary asks for an IOSurface with default
            // properties.
            let defaults = sys::cf_empty_dict(vt) as sys::CFTypeRef;
            entries.push((cv.io_surface_properties_key, defaults));
            entries.push((cv.metal_compatibility_key, vt.cf_boolean_true));
            owned.push(defaults);
        }
        let attributes = sys::cf_dict(vt, &entries);
        for value in owned {
            (vt.cf_release)(value);
        }
        attributes
    }
}

/// Take the picture an output callback was given: the frame (no `pts`
/// yet), the label of its samples and its `(width, height)`. With
/// `surfaces` the buffer is kept, unless it has no `IOSurface` after
/// all; otherwise it is copied.
///
/// # Safety
/// `buffer` must be a valid `CVPixelBuffer`.
pub unsafe fn capture(
    vt: &'static sys::Vtable,
    buffer: NonNull<c_void>,
    surfaces: bool,
) -> std::result::Result<(Frame, PixelFormat, (u32, u32)), String> {
    let raw = buffer.as_ptr();
    let shared = vt
        .cv_surfaces
        .as_ref()
        .is_some_and(|cv| surfaces && !unsafe { (cv.get_io_surface)(raw) }.is_null());
    let label = pixbuf::label_for_fourcc(unsafe { (vt.cv_pb_get_pixel_format)(raw) });
    let dims = unsafe { ((vt.cv_pb_get_width)(raw), (vt.cv_pb_get_height)(raw)) };
    if let (true, Some(label), (1.., 1..)) = (shared, label, dims) {
        unsafe { (vt.cf_retain)(raw) };
        let surface = Arc::new(PixelBuffer {
            vt,
            buffer,
            reading: Mutex::new(()),
        });
        let frame = Frame::Surface(SurfaceFrame::new(None, surface));
        return Ok((frame, label, (dims.0 as u32, dims.1 as u32)));
    }
    let (frame, label, dims) = unsafe { copy_out(vt, raw)? };
    Ok((Frame::Video(frame), label, dims))
}

/// Give a captured picture its timestamp and bring it from the `native`
/// label to the negotiated `target`. `None` when no conversion exists.
pub fn deliver(
    frame: Frame,
    native: PixelFormat,
    target: PixelFormat,
    pts: Option<i64>,
) -> Option<Frame> {
    match frame {
        Frame::Surface(mut s) => {
            s.pts = pts;
            pixbuf::same_layout(native, target).then_some(Frame::Surface(s))
        }
        Frame::Video(v) => {
            let mut v = pixbuf::deliver_as(v, native, target)?;
            v.pts = pts;
            Some(Frame::Video(v))
        }
        other => Some(other),
    }
}

/// [`pixbuf::pixel_buffer_to_frame`] with the base address locked.
///
/// # Safety
/// `buffer` must be a valid `CVPixelBuffer`.
unsafe fn copy_out(
    vt: &sys::Vtable,
    buffer: sys::CVImageBufferRef,
) -> std::result::Result<(VideoFrame, PixelFormat, (u32, u32)), String> {
    let ret = unsafe { (vt.cv_pb_lock)(buffer, K_CV_PIXEL_BUFFER_LOCK_FLAGS_READ_ONLY) };
    if ret != 0 {
        return Err(format!(
            "CVPixelBufferLockBaseAddress: {}",
            sys::describe_os_status(ret)
        ));
    }
    let frame = unsafe { pixbuf::pixel_buffer_to_frame(vt, buffer) };
    unsafe { (vt.cv_pb_unlock)(buffer, K_CV_PIXEL_BUFFER_LOCK_FLAGS_READ_ONLY) };
    frame
}

/// A decoded picture in its `CVPixelBuffer`, of which it owns one
/// reference.
struct PixelBuffer {
    vt: &'static sys::Vtable,
    buffer: NonNull<c_void>,
    /// Held while the base address is locked: Core Video does not say
    /// that several threads may lock and unlock one buffer at a time.
    reading: Mutex<()>,
}

// SAFETY: `CFRetain` / `CFRelease` may be called from any thread, the
// decoder has finished writing the picture when the callback runs and
// nothing here writes to it, and `reading` serialises the CPU access.
unsafe impl Send for PixelBuffer {}
unsafe impl Sync for PixelBuffer {}

impl VideoSurface for PixelBuffer {
    fn handle(&self) -> SurfaceHandle<'_> {
        // SAFETY: a live CVPixelBuffer with an IOSurface (`capture`), kept
        // alive by the reference `self` owns.
        SurfaceHandle::CvPixelBuffer(unsafe { ObjectRef::new(self.buffer) })
    }

    fn to_video_frame(&self) -> Result<VideoFrame> {
        let _reading = self.reading.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as for `handle`.
        unsafe { copy_out(self.vt, self.buffer.as_ptr()) }
            .map(|(frame, ..)| frame)
            .map_err(Error::other)
    }
}

impl Drop for PixelBuffer {
    fn drop(&mut self) {
        // SAFETY: gives back the reference taken in `capture`.
        unsafe { (self.vt.cf_release)(self.buffer.as_ptr()) };
    }
}

impl std::fmt::Debug for PixelBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // SAFETY: as for `handle`.
        let fourcc = unsafe { (self.vt.cv_pb_get_pixel_format)(self.buffer.as_ptr()) };
        write!(f, "CVPixelBuffer '{}'", pixbuf::fourcc_str(fourcc))
    }
}
