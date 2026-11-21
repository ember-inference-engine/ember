use std::ptr::addr_of_mut;
use std::{fmt, io};

use crate::error::{Error, ErrorKind};
use crate::utils::AutoEscape;
use crate::value::Value;

/// How should output be captured?
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[cfg_attr(feature = "unstable_machinery_serde", derive(serde::Serialize))]
pub enum CaptureMode {
    Capture,
    #[allow(unused)]
    Discard,
}

/// An abstraction over [`fmt::Write`](std::fmt::Write) for the rendering.
///
/// This is a utility type used in the engine which can be written into like one
/// can write into an [`std::fmt::Write`] value.  It's primarily used internally
/// in the engine but it's also passed to the custom formatter function.
pub struct Output<'a> {
    w: *mut (dyn fmt::Write + 'a),
    target: *mut (dyn fmt::Write + 'a),
    capture_stack: Vec<Option<BoundedString>>,
    /// The active capture's used bytes, saved for each enclosing capture.
    capture_used_stack: Vec<usize>,
    capture_used: usize,
    capture_exceeded: bool,
}

/// A captured block/filter body or a macro result must not outgrow the render
/// budget before it reaches the output sink. The buffer refuses a write that
/// would cross the limit, so the VM stops on the first byte over the bound
/// instead of building an unbounded `String` and checking its length
/// afterwards. The limit matches `MAX_STRING_CONCAT_LEN` in `value::ops` and
/// `MAX_RENDER_OUTPUT_BYTES` in ember's chat renderer; keep the three in sync.
pub(crate) const MAX_CAPTURE_BYTES: usize = 8 * 1024 * 1024;

pub(crate) struct BoundedString {
    text: String,
    limit: usize,
    exceeded: bool,
}

impl BoundedString {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            text: String::new(),
            limit,
            exceeded: false,
        }
    }

    pub(crate) fn with_capacity(limit: usize, capacity: usize) -> Self {
        Self {
            text: String::with_capacity(capacity.min(limit)),
            limit,
            exceeded: false,
        }
    }

    pub(crate) fn exceeded(&self) -> bool {
        self.exceeded
    }

    pub(crate) fn into_string(self) -> String {
        self.text
    }
}

impl fmt::Write for BoundedString {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let next = self.text.len().checked_add(text.len()).ok_or(fmt::Error)?;
        if next > self.limit {
            self.exceeded = true;
            return Err(fmt::Error);
        }
        self.text.push_str(text);
        Ok(())
    }

    fn write_char(&mut self, character: char) -> fmt::Result {
        self.write_str(character.encode_utf8(&mut [0; 4]))
    }
}

pub(crate) fn capture_limit_error() -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("captured block/filter output exceeds the {MAX_CAPTURE_BYTES}-byte render limit"),
    )
}

impl<'a> Output<'a> {
    /// Creates a new output.
    pub(crate) fn new(w: &'a mut (dyn fmt::Write + 'a)) -> Self {
        Self {
            w,
            target: w,
            capture_stack: Vec::new(),
            capture_used_stack: Vec::new(),
            capture_used: 0,
            capture_exceeded: false,
        }
    }

    /// Creates a null output that writes nowhere.
    pub(crate) fn null() -> Self {
        // The null writer also has a single entry on the discarding capture
        // stack.  In fact, `w` is more or less useless here as we always
        // shadow it.  This is done so that `is_discarding` returns true.
        Self {
            w: NullWriter::get_mut(),
            target: NullWriter::get_mut(),
            capture_stack: vec![None],
            capture_used_stack: Vec::new(),
            capture_used: 0,
            capture_exceeded: false,
        }
    }

    /// Begins capturing into a string or discard. Each active capture has its
    /// own byte budget: the enclosing capture's usage is saved here and restored
    /// by [`Self::end_capture`], so sequential captures start clean while a
    /// nested capture is still bounded independently.
    pub(crate) fn begin_capture(&mut self, mode: CaptureMode) {
        self.capture_used_stack.push(self.capture_used);
        self.capture_used = 0;
        self.capture_stack.push(match mode {
            CaptureMode::Capture => Some(BoundedString::new(MAX_CAPTURE_BYTES)),
            CaptureMode::Discard => None,
        });
        self.retarget();
    }

    /// Ends capturing and returns the captured string as value. The enclosing
    /// capture resumes with the usage it had before this one began; bytes the
    /// nested capture collected are charged to the nested buffer, and again to
    /// the outer capture only if its value is actually written there.
    pub(crate) fn end_capture(&mut self, auto_escape: AutoEscape) -> Value {
        let rv = if let Some(captured) = self.capture_stack.pop().unwrap() {
            let captured = captured.into_string();
            if !matches!(auto_escape, AutoEscape::None) {
                Value::from_safe_string(captured)
            } else {
                Value::from(captured)
            }
        } else {
            Value::UNDEFINED
        };
        self.capture_used = self.capture_used_stack.pop().unwrap_or(0);
        self.retarget();
        rv
    }

    /// Returns the typed error for a capture that crossed the byte bound. The
    /// VM calls this after evaluation so a block/filter body reports the
    /// capture limit instead of a generic formatting failure.
    pub(crate) fn capture_error(&self) -> Option<Error> {
        if self.capture_exceeded
            || self
                .capture_stack
                .iter()
                .flatten()
                .any(|capture| capture.exceeded())
        {
            Some(capture_limit_error())
        } else {
            None
        }
    }

    fn retarget(&mut self) {
        self.target = match self.capture_stack.last_mut() {
            Some(Some(stream)) => stream,
            Some(None) => NullWriter::get_mut(),
            None => self.w,
        };
    }

    #[inline(always)]
    fn target(&mut self) -> &mut dyn fmt::Write {
        // SAFETY: this is safe because we carefully maintain the capture stack
        // to update self.target whenever it's modified
        unsafe { &mut *self.target }
    }

    /// Returns `true` if the output is discarding.
    #[inline(always)]
    #[allow(unused)]
    pub(crate) fn is_discarding(&self) -> bool {
        matches!(self.capture_stack.last(), Some(None))
    }

    /// Writes some data to the underlying buffer contained within this output.
    #[inline]
    pub fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_capture_str(s)
    }

    /// Charges one write to the active capture's budget, then writes it to the
    /// active sink. Sequential captures each start at zero, and a nested capture
    /// has its own bound while the outer capture's prior usage is preserved for
    /// when it resumes.
    fn write_capture_str(&mut self, s: &str) -> fmt::Result {
        if matches!(self.capture_stack.last(), Some(Some(_))) {
            let next = self.capture_used.checked_add(s.len()).ok_or(fmt::Error)?;
            if next > MAX_CAPTURE_BYTES {
                self.capture_exceeded = true;
                return Err(fmt::Error);
            }
            self.capture_used = next;
        }
        self.target().write_str(s)
    }

    /// Writes some formatted information into this instance.
    #[inline]
    pub fn write_fmt(&mut self, a: fmt::Arguments<'_>) -> fmt::Result {
        fmt::write(self, a)
    }
}

impl fmt::Write for Output<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_capture_str(s)
    }

    #[inline]
    fn write_char(&mut self, c: char) -> fmt::Result {
        self.write_capture_str(c.encode_utf8(&mut [0; 4]))
    }

    #[inline]
    fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        fmt::write(self, args)
    }
}

pub struct NullWriter;

impl NullWriter {
    /// Returns a reference to the null writer.
    pub fn get_mut() -> &'static mut NullWriter {
        static mut NULL_WRITER: NullWriter = NullWriter;
        // SAFETY: this is safe as the null writer is a ZST
        unsafe { &mut *addr_of_mut!(NULL_WRITER) }
    }
}

impl fmt::Write for NullWriter {
    #[inline]
    fn write_str(&mut self, _s: &str) -> fmt::Result {
        Ok(())
    }

    #[inline]
    fn write_char(&mut self, _c: char) -> fmt::Result {
        Ok(())
    }
}

pub struct WriteWrapper<W> {
    pub w: W,
    pub err: Option<io::Error>,
}

impl<W> WriteWrapper<W> {
    /// Replaces the given error with the held error if available.
    pub fn take_err(&mut self, original: Error) -> Error {
        self.err
            .take()
            .map(|io_err| {
                Error::new(ErrorKind::WriteFailure, "I/O error during rendering")
                    .with_source(io_err)
            })
            .unwrap_or(original)
    }
}

impl<W: io::Write> fmt::Write for WriteWrapper<W> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.w.write_all(s.as_bytes()).map_err(|e| {
            self.err = Some(e);
            fmt::Error
        })
    }

    #[inline]
    fn write_char(&mut self, c: char) -> fmt::Result {
        self.w
            .write_all(c.encode_utf8(&mut [0; 4]).as_bytes())
            .map_err(|e| {
                self.err = Some(e);
                fmt::Error
            })
    }
}
