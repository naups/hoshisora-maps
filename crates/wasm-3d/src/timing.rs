use std::cell::{Cell, RefCell};

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen::prelude::wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

#[cfg(target_arch = "wasm32")]
fn clock_now_ms() -> f64 {
    now()
}

#[cfg(not(target_arch = "wasm32"))]
fn clock_now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;

    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

pub(crate) struct Profiler {
    enabled: Cell<bool>,
    timings_ms: RefCell<[f64; 3]>,
    clock: fn() -> f64,
}

impl Profiler {
    pub(crate) fn new() -> Self {
        Self::with_clock(clock_now_ms)
    }

    pub(crate) fn with_clock(clock: fn() -> f64) -> Self {
        Self {
            enabled: Cell::new(false),
            timings_ms: RefCell::new([-1.0; 3]),
            clock,
        }
    }

    pub(crate) fn set_enabled(&self, enabled: bool) {
        self.enabled.set(enabled);
        self.reset();
    }

    pub(crate) fn reset(&self) {
        *self.timings_ms.borrow_mut() = [-1.0; 3];
    }

    pub(crate) fn begin(&self) {
        if self.enabled.get() {
            self.reset();
        }
    }

    pub(crate) fn start(&self, phase: usize) -> Option<f64> {
        self.enabled.get().then(|| {
            debug_assert!(phase < 3);
            (self.clock)()
        })
    }

    pub(crate) fn finish(&self, phase: usize, start: Option<f64>) {
        if let Some(start) = start {
            debug_assert!(phase < 3);
            self.timings_ms.borrow_mut()[phase] = ((self.clock)() - start).max(0.0);
        }
    }

    pub(crate) fn take(&self) -> Vec<f64> {
        let timings = *self.timings_ms.borrow();
        self.reset();
        timings.into()
    }
}
