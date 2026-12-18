//! Windows Service Control Manager integration for `ibvap-server --service`.
//!
//! The dispatcher runs on its own thread so the tokio/axum listeners stay on
//! the main runtime. A stop control flips the shared `ServiceState`; the HTTP
//! server uses `with_graceful_shutdown` and waits on `stop_requested()`.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ServiceLifecycle {
    StartPending = 0,
    Running = 1,
    StopPending = 2,
    Stopped = 3,
}

impl ServiceLifecycle {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::StartPending,
            1 => Self::Running,
            2 => Self::StopPending,
            _ => Self::Stopped,
        }
    }
}

/// Small thread-safe life-cycle state machine (also unit-tested without SCM).
pub struct ServiceState {
    state: AtomicU8,
    stop: AtomicBool,
    stopped: AtomicBool,
}

impl ServiceState {
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(ServiceLifecycle::StartPending as u8),
            stop: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
        }
    }

    #[allow(dead_code)]
    pub fn state(&self) -> ServiceLifecycle {
        ServiceLifecycle::from_u8(self.state.load(Ordering::Acquire))
    }

    pub fn on_start(&self) {
        self.state
            .store(ServiceLifecycle::Running as u8, Ordering::Release);
    }

    pub fn on_stop_control(&self) {
        self.stop.store(true, Ordering::Release);
        self.state
            .store(ServiceLifecycle::StopPending as u8, Ordering::Release);
    }

    pub fn on_stopped(&self) {
        self.stopped.store(true, Ordering::Release);
        self.state
            .store(ServiceLifecycle::Stopped as u8, Ordering::Release);
    }

    pub fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

impl Default for ServiceState {
    fn default() -> Self {
        Self::new()
    }
}

pub static SERVICE_STATE: ServiceState = ServiceState::new();

pub fn stop_requested() -> bool {
    SERVICE_STATE.stop_requested()
}

/// Called by the server main before the SCM dispatcher accepts connections.
pub fn set_desired_state_running() {
    SERVICE_STATE.on_start();
}

/// Called after the HTTP listener has shut down gracefully.
pub fn mark_server_stopped() {
    if SERVICE_STATE.stop_requested() {
        SERVICE_STATE.on_stopped();
    }
}

#[cfg(windows)]
mod win {
    use super::SERVICE_STATE;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicPtr, Ordering};
    use std::sync::OnceLock;
    use std::time::Duration;
    use windows::core::PCWSTR;
    use windows::Win32::System::Services::{
        RegisterServiceCtrlHandlerW, SERVICE_ACCEPT_STOP, SERVICE_CONTROL_STOP,
        SERVICE_RUNNING, SERVICE_START_PENDING, SERVICE_STATUS, SERVICE_STATUS_CURRENT_STATE,
        SERVICE_STATUS_HANDLE, SERVICE_STOPPED, SERVICE_STOP_PENDING, SERVICE_TABLE_ENTRYW,
        SERVICE_WIN32_OWN_PROCESS, SetServiceStatus, StartServiceCtrlDispatcherW,
    };

    static SERVICE_NAME: OnceLock<Vec<u16>> = OnceLock::new();
    static STATUS_HANDLE: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

    unsafe fn publish(handle: SERVICE_STATUS_HANDLE, state: SERVICE_STATUS_CURRENT_STATE) {
        let status = SERVICE_STATUS {
            dwServiceType: SERVICE_WIN32_OWN_PROCESS,
            dwCurrentState: state,
            dwControlsAccepted: if state == SERVICE_RUNNING {
                SERVICE_ACCEPT_STOP
            } else {
                0
            },
            dwWin32ExitCode: 0,
            dwServiceSpecificExitCode: 0,
            dwCheckPoint: 0,
            dwWaitHint: 0,
        };
        let _ = unsafe { SetServiceStatus(handle, &status) };
    }

    unsafe extern "system" fn ctrl_handler(control: u32) {
        if control == SERVICE_CONTROL_STOP {
            SERVICE_STATE.on_stop_control();
            let ptr = STATUS_HANDLE.load(Ordering::Acquire);
            if !ptr.is_null() {
                let handle = SERVICE_STATUS_HANDLE(ptr);
                unsafe { publish(handle, SERVICE_STOP_PENDING) };
            }
        }
    }

    unsafe extern "system" fn service_main(_argc: u32, _argv: *mut windows::core::PWSTR) {
        let name = SERVICE_NAME
            .get()
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let handle = match unsafe {
            RegisterServiceCtrlHandlerW(PCWSTR(name.as_ptr()), Some(ctrl_handler))
        } {
            Ok(h) => h,
            Err(_) => return,
        };
        STATUS_HANDLE.store(handle.0, Ordering::Release);
        unsafe { publish(handle, SERVICE_START_PENDING) };
        SERVICE_STATE.on_start();
        unsafe { publish(handle, SERVICE_RUNNING) };

        while !SERVICE_STATE.stop_requested() {
            std::thread::sleep(Duration::from_millis(100));
        }
        unsafe { publish(handle, SERVICE_STOP_PENDING) };
        // Wait for the main axum task to drain connections and stop the
        // runtime hub (up to 5 s), then report STOPPED.
        for _ in 0..100 {
            if SERVICE_STATE.is_stopped() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        SERVICE_STATE.on_stopped();
        unsafe { publish(handle, SERVICE_STOPPED) };
        STATUS_HANDLE.store(std::ptr::null_mut(), Ordering::Release);
    }

    pub fn run_dispatcher(name: &str) -> Result<(), String> {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let _ = SERVICE_NAME.set(wide);
        let name_ptr = SERVICE_NAME
            .get()
            .map(|v| v.as_ptr() as *mut u16)
            .unwrap_or(std::ptr::null_mut());
        let table = [
            SERVICE_TABLE_ENTRYW {
                lpServiceName: windows::core::PWSTR(name_ptr),
                lpServiceProc: Some(service_main),
            },
            SERVICE_TABLE_ENTRYW {
                lpServiceName: windows::core::PWSTR(std::ptr::null_mut()),
                lpServiceProc: None,
            },
        ];
        unsafe { StartServiceCtrlDispatcherW(table.as_ptr()) }
            .map_err(|e| format!("StartServiceCtrlDispatcherW failed: {e}"))
    }
}

#[cfg(windows)]
pub fn run_dispatcher(name: &str) -> Result<(), String> {
    win::run_dispatcher(name)
}

#[cfg(not(windows))]
pub fn run_dispatcher(_name: &str) -> Result<(), String> {
    Err("Windows service mode (--service) is not supported on this platform".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_state_transitions_and_stop_is_sticky() {
        let st = ServiceState::new();
        assert_eq!(st.state(), ServiceLifecycle::StartPending);
        assert!(!st.stop_requested());
        st.on_start();
        assert_eq!(st.state(), ServiceLifecycle::Running);
        st.on_stop_control();
        assert_eq!(st.state(), ServiceLifecycle::StopPending);
        assert!(st.stop_requested());
        st.on_stopped();
        assert_eq!(st.state(), ServiceLifecycle::Stopped);
        // A second stop control keeps the stop request set.
        st.on_stop_control();
        assert!(st.stop_requested());
    }
}
