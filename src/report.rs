//! The call report (`Options::report`): one text line per event of a call,
//! in the order the call met them, and the times of the stages of the
//! round, or other step, in progress. The report reads and never decides:
//! no hook draws from a generator or changes the order of work.

use std::fmt::{self, Write};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use crate::ReportSink;
use crate::blocks;
use crate::os::{Resident, peak};

// call-report.5 cited-checked: pearce-2026 §2.2, Table 1 -- the share of F4's time spent in select, symbolic, encode, reduce, backsub, decode, and update differs by instance, symbolic 15.4% to 58.9% and reduce 0.8% to 62.0%; §2.1 outlines a round in those stages
/// A stage of a step of the call whose time the report gives. A round's
/// are `Select` to `Update`, in the order a round runs them, and `Record`
/// before `Reduce` as well (call-report.22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// The pairs selected and their rows, or the signature run's
    /// reductants.
    Select,
    /// Symbolic preprocessing: the rows' products and the reducers, or a
    /// replay's rows multiplied out.
    Symbolic,
    /// The columns sorted and mapped (`matrix::columns`).
    Encode,
    /// The reduction but its back-substitution.
    Reduce,
    Backsub,
    // call-report.6 design-checked -- the trace's and the learner's hooks of a round are a stage of their own, not folded into decode (not measured)
    /// The trace's and the learner's hooks of the round's matrix, and the
    /// rows that counted listed and sorted for the trace (f4-gfp.52).
    Record,
    /// The made rows as polynomials with their cofactors composed, and in
    /// the signature run the zero rows' syzygy signatures and the
    /// handover's tests.
    Decode,
    /// The new elements entered, with their pairs.
    Update,
    /// The generators read into a run's table.
    Read,
    /// The generators put in reduced row echelon form (`echelon::echelon`).
    Echelon,
    /// FGLM's staircase.
    Find,
    /// FGLM's change of the basis.
    Change,
    /// A run's image for the lift.
    Image,
    /// A text written.
    Text,
    /// The cofactor text over ℚ, which the lift writes element by element
    /// beside the basis text (`Text`).
    Cofactors,
    /// The checker.
    #[cfg_attr(
        not(feature = "checker"),
        allow(
            dead_code,
            reason = "a build without the checker has no check; the stage stays so that every build numbers the stages alike"
        )
    )]
    Check,
    // call-report.15 cited-checked: monagan-2015 §2.6, Table 4 -- the time over ℚ broken into the Gröbner bases modulo p, the Chinese remaindering, and the rational reconstruction; parisse-2019 §2 -- the lift is a loop of three steps, a basis modulo a prime, Chinese remaindering, and reconstruction attempts
    /// A prime's image merged into the terms of the lift's open elements.
    Merge,
    /// The lift's attempts at the rationals of its open elements.
    Reconstruct,
    /// The Chinese remainder step of a prime, which makes its constants of
    /// the conversion, and the append of its image to the open elements'
    /// images (q-lift-growth-time.11).
    Crt,
    /// The lifted basis checked against the image at the verification's
    /// prime.
    Verify,
    /// The plain run's compaction of its monomial table (`f4::compact`).
    Compact,
    /// The generators of degree 2 or more with the linear generators'
    /// pivots substituted (`substitute::substitute`).
    Substitute,
    // carried-entry-stage.4 design-checked -- a run's start before its first round is a stage of its own, not `Update`, a round's, taken for it (not measured)
    /// A run's start before its first round: its elements made monic, given
    /// their sugars, and entered with their pairs (`f4::run`,
    /// `f4::run_carried`, `f4::run_sig`).
    Enter,
}

/// The stages.
const STAGES: usize = Stage::Enter as usize + 1;

// call-report.8 design-checked -- a time is seconds with six decimals, not integer nanoseconds (not measured)
/// A duration as the report writes it: seconds, a point, and six decimals,
/// truncated to the microsecond.
pub(crate) struct Secs(pub(crate) Duration);

impl fmt::Display for Secs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let us = self.0.as_micros();
        write!(
            f,
            "{secs}.{micros:06}",
            secs = us / 1_000_000,
            micros = us % 1_000_000
        )
    }
}

/// A value of the call report, or, where it is absent, the word `.1`.
pub(crate) struct Or<'a, T>(pub(crate) Option<T>, pub(crate) &'a str);

impl<T: fmt::Display> fmt::Display for Or<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(v) => write!(f, "{v}"),
            None => f.write_str(self.1),
        }
    }
}

/// ` key=value`, or nothing where the value is None: a field that does not
/// apply is left out.
pub(crate) struct Opt<'a, T>(pub(crate) &'a str, pub(crate) Option<T>);

impl<T: fmt::Display> fmt::Display for Opt<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.1 {
            Some(v) => write!(f, " {key}={v}", key = self.0),
            None => Ok(()),
        }
    }
}

/// `on` or `off`.
pub(crate) fn on(b: bool) -> &'static str {
    if b { "on" } else { "off" }
}

/// `text` as a field's value: its words joined by `_`, and each `=` an
/// `_`, so the value holds no space, line feed, or `=`.
pub(crate) fn field_value(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<&str>>()
        .join("_")
        .replace('=', "_")
}

/// The bytes of CPUID's brand leaves: three leaves of four registers of four
/// bytes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(crate) const BRAND_BYTES: usize = 48;

/// The processor's name as a field's value, from the source that `host` has
/// for the target; None where there is none, or where it holds no word.
pub(crate) fn cpu() -> Option<String> {
    host::cpu()
}

// cpu-brand-nul.1 practice-checked: the NUL-terminated string -- the brand is the bytes before the first NUL byte of CPUID's 48, all 48 where none is NUL, not the bytes with NUL bytes trimmed at their two ends alone, with every NUL removed, or with a NUL taken as a space, each of which keeps bytes past the brand's terminator
// cpu-brand-nul.2 practice-checked: U+FFFD substitution (lossy UTF-8 decoding) -- a byte before the NUL that is no UTF-8 stands in the field as U+FFFD, the field kept, not the call failed nor the field `none`, as no result of the call depends on the field (not measured)
/// The text of `bytes` as a field's value (`field_value`): the bytes before
/// the first NUL byte, all of them where none is NUL, each sequence of them
/// that is no UTF-8 as U+FFFD; None where they hold no word.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_os = "linux",
    target_os = "macos",
    test
))]
fn text_before_nul(bytes: &[u8]) -> Option<String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = field_value(&String::from_utf8_lossy(&bytes[..end]));
    if text.is_empty() { None } else { Some(text) }
}

// cpu-brand-nul.3 design-checked -- `brand` makes the field from the bytes, apart from the reads of CPUID in `cpu`, not the bytes reached through `cpu` alone, so that the test code gives it bytes no processor here returns (not measured)
/// The brand string of `bytes`, the bytes of the brand leaves in order, as a
/// field's value (`text_before_nul`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(crate) fn brand(bytes: &[u8; BRAND_BYTES]) -> Option<String> {
    text_before_nul(bytes)
}

/// The fields of the signature, each its lowest bit and its width: Intel's
/// SDM vol. 2A, CPUID leaf 01H, and AMD's APM vol. 3, CPUID `Fn0000_0001_EAX`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const STEPPING: (u32, u32) = (0, 4);
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const BASE_MODEL: (u32, u32) = (4, 4);
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const BASE_FAMILY: (u32, u32) = (8, 4);
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const EXTENDED_MODEL: (u32, u32) = (16, 4);
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const EXTENDED_FAMILY: (u32, u32) = (20, 8);

/// The base family to which the extended family is added, and whose model,
/// as family 6's, the extended model widens.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const FAMILY_EXTENDED: u32 = 0xF;

/// The other base family whose model the extended model widens: Intel's.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
const FAMILY_SIX: u32 = 0x6;

/// The field of `register` that starts at bit `at` and is `width` bits wide.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", any(target_os = "linux", windows)),
    test
))]
fn bits(register: u32, (at, width): (u32, u32)) -> u32 {
    debug_assert!(width < u32::BITS && at + width <= u32::BITS);
    (register >> at) & ((1 << width) - 1)
}

/// The family, the model, and the stepping that the signature `eax` of
/// CPUID's leaf 1 names, as Linux's `/proc/cpuinfo` gives them.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(crate) fn signature(eax: u32) -> [u32; 3] {
    let field = |at_width| bits(eax, at_width);
    let base_family = field(BASE_FAMILY);
    let family = if base_family == FAMILY_EXTENDED {
        base_family + field(EXTENDED_FAMILY)
    } else {
        base_family
    };
    let model = if base_family == FAMILY_EXTENDED || base_family == FAMILY_SIX {
        (field(EXTENDED_MODEL) << BASE_MODEL.1) | field(BASE_MODEL)
    } else {
        field(BASE_MODEL)
    };
    [family, model, field(STEPPING)]
}

// The fields of aarch64's `MIDR_EL1`, each its lowest bit and its width:
// Arm's Architecture Reference Manual.
#[cfg(any(all(target_arch = "aarch64", any(target_os = "linux", windows)), test))]
const IMPLEMENTER: (u32, u32) = (24, 8);
#[cfg(any(all(target_arch = "aarch64", any(target_os = "linux", windows)), test))]
const VARIANT: (u32, u32) = (20, 4);
#[cfg(any(all(target_arch = "aarch64", any(target_os = "linux", windows)), test))]
const PART: (u32, u32) = (4, 12);
#[cfg(any(all(target_arch = "aarch64", any(target_os = "linux", windows)), test))]
const REVISION: (u32, u32) = (0, 4);

/// `<implementer>-<part>.<variant>.<revision>` of the value `midr` of
/// `MIDR_EL1`, such as `0x41-0xd0b.4.1`.
#[cfg(any(all(target_arch = "aarch64", any(target_os = "linux", windows)), test))]
fn midr_fields(midr: u32) -> String {
    format!(
        "{implementer:#04x}-{part:#05x}.{variant}.{revision}",
        implementer = bits(midr, IMPLEMENTER),
        part = bits(midr, PART),
        variant = bits(midr, VARIANT),
        revision = bits(midr, REVISION),
    )
}

/// `midr_fields` of the register as Linux's sysfs writes it, in hexadecimal
/// after `0x`; None for any other text.
#[cfg(any(all(target_arch = "aarch64", target_os = "linux"), test))]
pub(crate) fn midr_id(register: &str) -> Option<String> {
    let midr = u32::from_str_radix(register.trim().strip_prefix("0x")?, 16).ok()?;
    Some(midr_fields(midr))
}

/// The value of the first line of `/proc/cpuinfo`, `text`, whose key is
/// `key`; None where there is no such line, or its value is empty.
#[cfg(any(
    all(
        target_os = "linux",
        not(any(target_arch = "x86", target_arch = "x86_64"))
    ),
    test
))]
fn cpuinfo_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(k, _)| k.trim() == key)
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

/// The processor's name from `/proc/cpuinfo`, under the first of the keys
/// that Linux's architectures give it which the text holds.
#[cfg(any(
    all(
        target_os = "linux",
        not(any(target_arch = "x86", target_arch = "x86_64"))
    ),
    test
))]
pub(crate) fn cpuinfo_name(text: &str) -> Option<String> {
    ["model name", "cpu model", "uarch", "cpu"]
        .into_iter()
        .find_map(|key| cpuinfo_value(text, key))
        .map(field_value)
}

/// `<mvendorid>-<marchid>.<mimpid>` as the `/proc/cpuinfo` of RISC-V holds
/// them for its first hart.
#[cfg(any(all(target_arch = "riscv64", target_os = "linux"), test))]
pub(crate) fn riscv_cpuinfo_id(text: &str) -> Option<String> {
    let value = |key| cpuinfo_value(text, key).map(field_value);
    Some(format!(
        "{vendor}-{arch}.{implementation}",
        vendor = value("mvendorid")?,
        arch = value("marchid")?,
        implementation = value("mimpid")?,
    ))
}

/// Which processor it is, as a field's value, from the source that `host`
/// has for the target; None where there is none, or where it names none. The
/// name (`cpu`) does not tell one revision of a part from another.
pub(crate) fn cpu_id() -> Option<String> {
    host::cpu_id()
}

/// The processor from CPUID, whatever the system: the brand string, and the
/// vendor and the signature as `<vendor>-<family>.<model>.<stepping>` in
/// decimal, such as `GenuineIntel-6.183.1`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod host {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;
    use std::ops::RangeInclusive;

    use super::{BRAND_BYTES, brand, field_value, signature};

    /// The leaf of CPUID whose `eax` is the highest extended leaf.
    const EXTENDED_LEAVES: u32 = 0x8000_0000;

    /// The leaves of CPUID that hold the processor's brand string, in order,
    /// each in `eax`, `ebx`, `ecx`, and `edx`.
    const BRAND_LEAVES: RangeInclusive<u32> = 0x8000_0002..=0x8000_0004;

    /// The leaf of CPUID that holds the vendor string in `ebx`, `edx`, and
    /// `ecx`, in that order.
    const VENDOR_LEAF: u32 = 0;

    /// The leaf of CPUID whose `eax` is the processor's signature
    /// (`signature`).
    const SIGNATURE_LEAF: u32 = 1;

    pub(super) fn cpu() -> Option<String> {
        if __cpuid(EXTENDED_LEAVES).eax < *BRAND_LEAVES.end() {
            return None;
        }
        let mut bytes = [0; BRAND_BYTES];
        let read = BRAND_LEAVES
            .map(__cpuid)
            .flat_map(|r| [r.eax, r.ebx, r.ecx, r.edx])
            .flat_map(u32::to_le_bytes);
        for (byte, b) in bytes.iter_mut().zip(read) {
            *byte = b;
        }
        brand(&bytes)
    }

    pub(super) fn cpu_id() -> Option<String> {
        let leaf = __cpuid(VENDOR_LEAF);
        let bytes: Vec<u8> = [leaf.ebx, leaf.edx, leaf.ecx]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let vendor = field_value(&String::from_utf8_lossy(&bytes));
        if vendor.is_empty() {
            return None;
        }
        let [family, model, stepping] = signature(__cpuid(SIGNATURE_LEAF).eax);
        Some(format!("{vendor}-{family}.{model}.{stepping}"))
    }
}

/// The processor as Linux shows it where it is no x86: the machine's model
/// from the device tree, or else the name in `/proc/cpuinfo`; and the
/// identification of an Arm or a RISC-V core.
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86", target_arch = "x86_64"))
))]
mod host {
    use std::fs;

    #[cfg(target_arch = "aarch64")]
    use super::midr_id;
    #[cfg(target_arch = "riscv64")]
    use super::riscv_cpuinfo_id;
    use super::{cpuinfo_name, text_before_nul};

    /// Where Linux shows the model that the device tree gives the machine.
    const DEVICE_TREE_MODEL: &str = "/proc/device-tree/model";
    const CPUINFO: &str = "/proc/cpuinfo";

    pub(super) fn cpu() -> Option<String> {
        fs::read(DEVICE_TREE_MODEL)
            .ok()
            .and_then(|bytes| text_before_nul(&bytes))
            .or_else(|| cpuinfo_name(&fs::read_to_string(CPUINFO).ok()?))
    }

    /// Of the core the call runs on.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn cpu_id() -> Option<String> {
        // SAFETY: `sched_getcpu` takes no argument and only says which core
        // runs its caller.
        let core = u32::try_from(unsafe { libc::sched_getcpu() }).ok()?;
        let register = format!("/sys/devices/system/cpu/cpu{core}/regs/identification/midr_el1");
        midr_id(&fs::read_to_string(register).ok()?)
    }

    #[cfg(target_arch = "riscv64")]
    pub(super) fn cpu_id() -> Option<String> {
        riscv_cpuinfo_id(&fs::read_to_string(CPUINFO).ok()?)
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    pub(super) fn cpu_id() -> Option<String> {
        None
    }
}

/// The processor from macOS's `sysctl` on Apple's own: the brand string, and
/// the CPU family as `Apple-<family>` in hexadecimal.
#[cfg(all(
    target_os = "macos",
    not(any(target_arch = "x86", target_arch = "x86_64"))
))]
mod host {
    use std::ffi::CStr;
    use std::ptr;

    use super::text_before_nul;

    const BRAND: &CStr = c"machdep.cpu.brand_string";
    const FAMILY: &CStr = c"hw.cpufamily";
    /// Room for a brand string.
    const NAME_BYTES: usize = 128;

    /// Reads the value `name` into `into` and gives the bytes written; None
    /// where the kernel has no such value, or `into` is too short for it.
    fn sysctl(name: &CStr, into: &mut [u8]) -> Option<usize> {
        let mut len = into.len();
        // SAFETY: `name` ends in a NUL, `len` is the length of `into`, and the
        // null new value sets nothing.
        let status = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                into.as_mut_ptr().cast(),
                &raw mut len,
                ptr::null_mut(),
                0,
            )
        };
        (status == 0).then_some(len)
    }

    pub(super) fn cpu() -> Option<String> {
        let mut bytes = [0; NAME_BYTES];
        let len = sysctl(BRAND, &mut bytes)?;
        text_before_nul(bytes.get(..len)?)
    }

    pub(super) fn cpu_id() -> Option<String> {
        let mut family = [0; size_of::<u32>()];
        let len = sysctl(FAMILY, &mut family)?;
        let id = u32::from_ne_bytes(family);
        (len == family.len()).then(|| format!("Apple-{id:#010x}"))
    }
}

/// The processor from Windows's registry where it is no x86: the name, and
/// the identification (`midr_fields`) of the core the call runs on.
#[cfg(all(windows, not(any(target_arch = "x86", target_arch = "x86_64"))))]
mod host {
    use std::ptr;

    use windows_sys::Win32::Foundation::ERROR_SUCCESS;
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_QWORD, RRF_RT_REG_SZ, RegGetValueW,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessorNumber;

    use super::field_value;
    #[cfg(target_arch = "aarch64")]
    use super::midr_fields;

    /// Room for a processor's name, in UTF-16 units.
    const NAME_UNITS: usize = 128;

    /// `text` in UTF-16 with a NUL after it.
    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    /// Reads the value `name`, of the type `kind` allows, of the key of the
    /// core the call runs on into `into`, and gives the bytes written; None
    /// where there is no such value, or `into` is too short for it.
    fn value<T: Copy>(name: &str, kind: u32, into: &mut [T]) -> Option<usize> {
        // SAFETY: takes no argument.
        let core = unsafe { GetCurrentProcessorNumber() };
        let key = wide(&format!(
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\{core}"
        ));
        let name = wide(name);
        let mut bytes = u32::try_from(size_of_val(into)).ok()?;
        // SAFETY: `key` and `name` end in a NUL, and `bytes` is the size of
        // `into`, whose elements are integers.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                name.as_ptr(),
                kind,
                ptr::null_mut(),
                into.as_mut_ptr().cast(),
                &raw mut bytes,
            )
        };
        (status == ERROR_SUCCESS).then_some(bytes as usize)
    }

    pub(super) fn cpu() -> Option<String> {
        let mut units = [0u16; NAME_UNITS];
        let bytes = value("ProcessorNameString", RRF_RT_REG_SZ, &mut units)?;
        let text = String::from_utf16_lossy(units.get(..bytes / size_of::<u16>())?);
        Some(field_value(text.trim_end_matches('\0'))).filter(|name| !name.is_empty())
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn cpu_id() -> Option<String> {
        // Windows names `MIDR_EL1` `CP 4000`.
        let mut midr = [0u64];
        let bytes = value("CP 4000", RRF_RT_REG_QWORD, &mut midr)?;
        let low = u32::try_from(midr[0] & u64::from(u32::MAX)).ok()?;
        (bytes == size_of::<u64>()).then(|| midr_fields(low))
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub(super) fn cpu_id() -> Option<String> {
        None
    }
}

/// A target with no source of the processor's name.
#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_os = "linux",
    target_os = "macos",
    windows
)))]
mod host {
    pub(super) fn cpu() -> Option<String> {
        None
    }

    pub(super) fn cpu_id() -> Option<String> {
        None
    }
}

/// The names of the extensions offered, joined by `,`; None where none is.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    test
))]
pub(crate) fn offered_names(offered: &[(&str, bool)]) -> Option<String> {
    let names: Vec<&str> = offered
        .iter()
        .filter(|(_, on)| *on)
        .map(|(name, _)| *name)
        .collect();
    if names.is_empty() {
        None
    } else {
        Some(names.join(","))
    }
}

/// The instruction set extensions beyond the baseline of x86 or of aarch64
/// that the processor and the system offer, and on wasm32 `simd128` where the
/// build has it, by `std`'s names, joined by `,`, as a field's value; None on
/// another architecture, or where there is none of them. A time of one machine
/// is read against another's by what each offers.
pub(crate) fn simd() -> Option<String> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        macro_rules! offered {
            ($($name:tt),*) => {
                [$(($name, std::arch::is_x86_feature_detected!($name))),*]
            };
        }
        offered_names(&offered!(
            "sse3",
            "ssse3",
            "sse4.1",
            "sse4.2",
            "popcnt",
            "lzcnt",
            "bmi1",
            "bmi2",
            "pclmulqdq",
            "avx",
            "avx2",
            "fma",
            "gfni",
            "vpclmulqdq",
            "avx512f",
            "avx512dq",
            "avx512bw",
            "avx512vl",
            "avx512ifma",
            "avx512vbmi2",
            "avx512vpopcntdq"
        ))
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! offered {
            ($($name:tt),*) => {
                [$(($name, std::arch::is_aarch64_feature_detected!($name))),*]
            };
        }
        offered_names(&offered!(
            "aes", "pmull", "sha2", "sha3", "crc", "lse", "rdm", "fp16", "fhm", "fcma", "dotprod",
            "rcpc", "i8mm", "bf16", "sve", "sve2"
        ))
    }
    #[cfg(target_arch = "wasm32")]
    {
        offered_names(&[("simd128", cfg!(target_feature = "simd128"))])
    }
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    {
        None
    }
}

/// The operating system the program is built for, by `std`'s name, such as
/// `linux` or `macos`; None where the target has none.
pub(crate) fn os() -> Option<&'static str> {
    Some(std::env::consts::OS).filter(|os| !os.is_empty())
}

/// How a plain round that combines rows reduces the rows to reduce after
/// its first block (`matrix::reduce`): as random combinations of blocks, or
/// each on its own with the tests of rows that reduce to zero.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RoundMode {
    Blocks,
    Rows,
}

impl fmt::Display for RoundMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            RoundMode::Blocks => "blocks",
            RoundMode::Rows => "rows",
        })
    }
}

/// What a round's line holds besides its counts' growth and its stage
/// times, as the run knows it once `Stats` has counted the round.
pub(crate) struct Round {
    pub(crate) number: u32,
    pub(crate) degree: u32,
    pub(crate) pairs: usize,
    pub(crate) rows: usize,
    pub(crate) given: usize,
    // rebuilt-reducer-time.9 design-checked -- the round line names the reducer rows taken from the matrix before, kept=<n>, not no figure nor the entries taken
    /// The reducer rows the round took from the matrix before.
    pub(crate) kept: usize,
    pub(crate) columns: usize,
    pub(crate) entries: usize,
    // column-index-peak.14 design-checked -- the round line and the inter line name the bytes of an entry of their matrix's column index, index=<2|4>, not no figure, so that the test code tells a narrow matrix from a wide one by the report and a reader which matrices took 2 bytes (not measured)
    /// The bytes of an entry of the matrix's column index, 2 or 4.
    pub(crate) index: usize,
    pub(crate) pivots: usize,
    pub(crate) zero: u64,
    /// None where the plain run combined rows, which names none.
    pub(crate) zero_rows: Option<usize>,
    pub(crate) reductions: u64,
    pub(crate) bands: bool,
    // gf2-reduction-time.17 design-checked -- the round line names packed=<words> where the round reduced in packed rows and packed=no where not, after bands, and the read line and the run line name field=gf2, not no field for it nor a line of its own (not measured)
    /// The K columns' words where the round reduced in packed rows.
    pub(crate) packed: Option<u32>,
    // reduce-threads.13 design-checked -- the round line names shared=<s>, the sweeps the round shared, after packed, where the call may use more than one thread, a replay's round 0, not no figure (not measured)
    /// The sweeps the round's reduction shared over the call's threads
    /// (`share::Share`), 0 where it shared none.
    pub(crate) shared: u64,
    // unshared-reduce-threads.14 design-checked -- the round line names fanned=<f>, the jobs the round's helpers ran, after shared, where the call may use more than one thread, not no figure, the batches, nor the combinations dropped (not measured)
    /// The jobs the call's helpers ran in the batches of the round's blocks
    /// (`fanout::run`), and the parts they ran in the round's flow and
    /// batches in packed rows (`packed::Rows::jobs`), 0 where none ran.
    pub(crate) fanned: u64,
    // backsub-eight-threads.10 design-checked -- the round line names backsub-fanned=<b>, the jobs the call's helpers ran in the round's back-substitution, after fanned, where the call may use more than one thread, not the jobs counted in fanned, as gf2-packed-reduce-threads.16 counts the packed parts there, nor no figure (not measured)
    // gf2-packed-backsub-threads.11 design-checked -- the round line's backsub-fanned counts the parts the helpers ran in the split's tasks of a round in packed rows, not the parts counted in fanned, as gf2-packed-reduce-threads.16 counts the forward reduction's (not measured)
    /// The jobs the call's helpers ran in the batches of the round's
    /// back-substitution (`Reducer::back_batches`), and the parts they ran
    /// in its split in packed rows (`packed::Rows::back_substitute_split`),
    /// 0 where none ran.
    pub(crate) backsub_fanned: u64,
    // gf2-pair-update-threads.16 design-checked -- the round line names update-fanned=<u>, the parts the call's helpers ran in the round's enter, after fanned, where the call may use more than one thread, not the parts counted in fanned, which names the reductions' jobs, nor no figure (not measured)
    // sig-update-threads.10 design-checked -- the signature run's round line names the parts the call's helpers ran in the round's enters as update-fanned, the field that names the plain run's enter's, not a field of its own (not measured)
    /// The parts the call's helpers ran in the enter after the round: in
    /// the batch of the plain run's (`pairs::update_all`), or in the
    /// assessments of the signature run's (`f4::SigRun::assess_all`); 0
    /// where they ran none.
    pub(crate) update_fanned: u64,
    // columns-eight-threads.14 design-checked -- no report line names the steps of a round's numbering spread over the call's crew, not a field of the round line, as the spread changes no count the report holds and the test code counts the tasks (not measured)
    // short-row-reduce-time.6 design-checked -- the round line names the round's mode, mode=<blocks|rows>, after bands, and zero-rows stands in the rows' mode, not no field nor the mode on the run line
    /// The mode the plain run's round reduced the rows after its first
    /// block in, where the run combines rows; None elsewhere.
    pub(crate) mode: Option<RoundMode>,
    // gf2-forced-zeros-time.13 design-checked -- the round line names the sketches' draws, sketches=<k>, after mode, where the round took the sketches, and the run line reduce=sketches, not the rows a sketch ruled zero as a field of their own, which zero-rows less zero gives (not measured)
    /// The sketches' draws where the plain round over GF(2) took the
    /// sketches; None elsewhere.
    pub(crate) sketches: Option<u32>,
    /// The signature run's pending signatures taken since its last round,
    /// and those of them that gave no reductant.
    pub(crate) pending: Option<(usize, usize)>,
    // redundant-round-pairs.7 design-checked -- the plain run's round line names the pairs of its sugar its selection left, deferred=<n> before left, 0 where it took them all, not a round line without them nor a line of its own
    /// The plain run's pairs of the round's sugar its selection left in the
    /// pair set.
    pub(crate) deferred: Option<usize>,
    /// The plain run's pairs left after the round: after its update, or
    /// after its selection where it made a constant.
    pub(crate) left: Option<usize>,
}

// call-report.1 design-checked -- the report is text, a line per event in the order met: seconds since the call's start, a kind, and key=value fields, not JSON Lines nor a typed list of events in the outcome (not measured)
/// The report of one call: its lines so far, and the stage times of the
/// step in progress.
pub(crate) struct Report {
    /// The call's start, `call::call`'s.
    start: Instant,
    /// The lines so far.
    text: String,
    /// Takes each line as it is written, until a write fails.
    sink: Option<ReportSink>,
    /// The error of the write that failed, after which `sink` is None.
    sink_error: Option<String>,
    /// Where the last stage ended.
    last: Instant,
    /// The stage times of the step in progress, by `Stage`.
    times: [Duration; STAGES],
    /// The budget's counts, subtracted and added, when the step opened.
    counts: (u64, u64),
    /// The current run's `run` line.
    run: Instant,
    /// The runs started so far.
    runs: u32,
    /// A round `Stats` has counted whose line is not written yet, with its
    /// counts' growth.
    round: Option<(Round, (u64, u64))>,
    /// The resident set in bytes when the report began; None where it
    /// could not be read.
    rss: Option<u64>,
    /// Whether the call may use more than one thread, so that its round
    /// lines name `shared`, `fanned`, `backsub-fanned`, and `update-fanned`
    /// (`threads`), and its inter lines `fanned` (`on_threads`).
    threads: bool,
}

impl Report {
    // report-peak-inherited.2 design-checked -- the start figure is the resident set of /proc/self/statm through os's Resident, the one reader of the resident set, not VmRSS of /proc/self/status read beside the peak
    // report-peak-inherited.3 design-checked -- the high-water mark is not reset before the call, the crate being a library whose host may measure its own peak across calls, not a write of 5 to /proc/self/clear_refs at the call's start
    /// The report of a call that started at `start`, with no line, each
    /// line also written to `sink` where there is one.
    pub(crate) fn new(start: Instant, sink: Option<ReportSink>) -> Report {
        Report::begun(start, sink, Resident::open().and_then(|r| r.bytes()))
    }

    // q-replays-threads.16 design-checked -- a job's report takes the call report's start figure of the resident set, not a read of its own, which no reader of a job's report takes and which would read the resident set at every job (not measured)
    /// The report of a job the call runs on another thread: the call's
    /// start, no sink, and no line. `append` takes its lines into the
    /// call's report.
    pub(crate) fn job(&self) -> Report {
        Report {
            threads: self.threads,
            ..Report::begun(self.start, None, self.rss)
        }
    }

    /// A report with no line, from `start`, with `sink`, and with `rss` its
    /// start figure.
    fn begun(start: Instant, sink: Option<ReportSink>, rss: Option<u64>) -> Report {
        Report {
            start,
            text: String::new(),
            sink,
            sink_error: None,
            last: start,
            times: [Duration::ZERO; STAGES],
            counts: (0, 0),
            run: start,
            runs: 0,
            round: None,
            rss,
            threads: false,
        }
    }

    /// Notes the threads the call may use: past one, its round lines name
    /// `shared`, `fanned`, `backsub-fanned`, and `update-fanned`.
    pub(crate) fn threads(&mut self, threads: NonZeroUsize) {
        self.threads = threads.get() > 1;
    }

    /// `figure` where the call may use more than one thread, None else: a
    /// line's field that names what the call's helpers ran.
    pub(crate) fn on_threads<T>(&self, figure: T) -> Option<T> {
        self.threads.then_some(figure)
    }

    /// The resident set in bytes when the report began, and the process's
    /// peak resident set now (`os::peak`); None where either cannot be
    /// read.
    pub(crate) fn rss(&self) -> Option<(u64, u64)> {
        Some((self.rss?, peak()?))
    }

    /// Writes the line of kind `kind`: the time since the call's start, the
    /// kind, and `fields`, which the caller formats as ` key=value` pairs.
    /// A counted round whose line is not written yet is written first.
    pub(crate) fn line(&mut self, kind: &str, fields: fmt::Arguments<'_>) {
        self.flush();
        self.write(kind, fields);
    }

    // hard-memory-ceiling.20 design-checked -- a line's growth of the report's text is announced with no check, not asked of `room`, whose stop a line has no way to return, nor a line left out, which the report's contract that it holds every line forbids: where the text passes the limit the call's next tick stops it by `OVER` (not measured)
    /// Writes a line as `split` reads it: `{time} {kind}{fields}`.
    fn write(&mut self, kind: &str, fields: fmt::Arguments<'_>) {
        blocks::announce_text(&self.text, blocks::LINE);
        let time = Secs(self.start.elapsed());
        let from = self.text.len();
        #[allow(
            clippy::let_underscore_must_use,
            reason = "a String takes every write, and no Display written here fails"
        )]
        let _: fmt::Result = writeln!(self.text, "{time} {kind}{fields}");
        if let Some(sink) = &self.sink
            && let Err(e) = sink.put(&self.text[from..])
        {
            self.sink_error = Some(e.to_string());
            self.sink = None;
        }
    }

    /// Writes the `run` line of the next run, its number first, and starts
    /// its time.
    pub(crate) fn run(&mut self, fields: fmt::Arguments<'_>) {
        self.flush();
        self.runs += 1;
        self.run = Instant::now();
        let number = self.runs;
        self.write("run", format_args!(" number={number}{fields}"));
    }

    // q-replays-threads.7 design-checked -- a job's lines stand in the call report at the job's take, in the order of the jobs, each timed at its append and its run numbers following the call's, not the lines written as they come nor with their own times, which would fall below the line before (not measured)
    /// Writes the lines of `job`, a report `job` made, after the call's
    /// own: each timed at its write here in place of its own time, and in a
    /// `run` or `ran` line the number k as the call's runs plus k. The
    /// call's runs grow by the job's. Both reports' counted rounds are
    /// written first.
    pub(crate) fn append(&mut self, mut job: Report) {
        self.flush();
        job.flush();
        for line in job.text.lines() {
            let (kind, fields) = split(line);
            match kind {
                "run" | "ran" => {
                    let (k, rest) = numbered(fields);
                    let number = self.runs + k;
                    self.write(kind, format_args!(" number={number}{rest}"));
                }
                _ => self.write(kind, format_args!("{fields}")),
            }
        }
        self.runs += job.runs;
    }

    /// The current run's number.
    pub(crate) fn runs(&self) -> u32 {
        self.runs
    }

    /// The time since the current run's `run` line.
    pub(crate) fn since_run(&self) -> Duration {
        self.run.elapsed()
    }

    /// The time since the call's start.
    pub(crate) fn since_start(&self) -> Duration {
        self.start.elapsed()
    }

    /// Opens a step: every stage time zero, its start now, and the
    /// budget's counts `counts` noted.
    pub(crate) fn open(&mut self, counts: (u64, u64)) {
        self.times = [Duration::ZERO; STAGES];
        self.counts = counts;
        self.last = Instant::now();
    }

    // call-report.7 design-checked -- a stage's time is the time between two marks, each a read of the monotonic clock, not the CPU's cycle counter nor sampling (not measured)
    /// Ends `stage`: the time since the last mark, or since `open`, is
    /// added to it.
    pub(crate) fn mark(&mut self, stage: Stage) {
        let now = Instant::now();
        self.times[stage as usize] += now - self.last;
        self.last = now;
    }

    /// The time of `stage` in the open step.
    pub(crate) fn time(&self, stage: Stage) -> Duration {
        self.times[stage as usize]
    }

    /// How much the budget's counts `counts` grew since the step opened.
    pub(crate) fn grown(&self, counts: (u64, u64)) -> (u64, u64) {
        (counts.0 - self.counts.0, counts.1 - self.counts.1)
    }

    // call-report.19 design-checked -- every round Stats counts gets its line, a round a halt ends in its decode or its update before the next line, not no line for such a round (not measured)
    /// Notes the round `Stats` has counted, with the budget's counts
    /// `counts`: its line is written by `end_round`, or before the next
    /// line where a halt ends the round first.
    pub(crate) fn counted(&mut self, round: Round, counts: (u64, u64)) {
        self.flush();
        let grown = self.grown(counts);
        self.round = Some((round, grown));
    }

    /// Writes the counted round's line, with `left` the pairs the update
    /// left, or the selection where the round made a constant, where the run
    /// is the plain run, and `update_fanned` the parts the call's helpers
    /// ran in the round's enter.
    pub(crate) fn end_round(&mut self, left: Option<usize>, update_fanned: u64) {
        if let Some((round, _)) = &mut self.round {
            round.left = left;
            round.update_fanned = update_fanned;
        }
        self.flush();
    }

    /// Writes the counted round's line where there is one, its stages' times
    /// as they stand.
    fn flush(&mut self) {
        let Some((r, (subtracted, added))) = self.round.take() else {
            return;
        };
        let t = self.times.map(Secs);
        let pending = r.pending.map(|p| p.0);
        let dropped = r.pending.map(|p| p.1);
        self.write(
            "round",
            format_args!(
                " number={number} degree={degree} pairs={pairs} rows={rows} given={given} \
                 kept={kept} columns={columns} entries={entries} index={index} pivots={pivots} \
                 zero={zero}{zero_rows} \
                 reductions={reductions} subtracted={subtracted} added={added} \
                 bands={bands} packed={packed}{shared}{fanned}{backsub_fanned}{update_fanned}{mode}{sketches}{pending}{dropped}{deferred}{left} \
                 select={select} symbolic={symbolic} encode={encode} reduce={reduce} \
                 backsub={backsub} record={record} decode={decode} update={update}",
                number = r.number,
                degree = r.degree,
                pairs = r.pairs,
                rows = r.rows,
                given = r.given,
                kept = r.kept,
                columns = r.columns,
                entries = r.entries,
                index = r.index,
                pivots = r.pivots,
                zero = r.zero,
                zero_rows = Opt("zero-rows", r.zero_rows),
                reductions = r.reductions,
                bands = if r.bands { "yes" } else { "no" },
                packed = Or(r.packed, "no"),
                shared = Opt("shared", self.threads.then_some(r.shared)),
                fanned = Opt("fanned", self.threads.then_some(r.fanned)),
                backsub_fanned = Opt("backsub-fanned", self.threads.then_some(r.backsub_fanned)),
                update_fanned = Opt("update-fanned", self.threads.then_some(r.update_fanned)),
                mode = Opt("mode", r.mode),
                sketches = Opt("sketches", r.sketches),
                pending = Opt("pending", pending),
                dropped = Opt("dropped", dropped),
                deferred = Opt("deferred", r.deferred),
                left = Opt("left", r.left),
                select = t[Stage::Select as usize],
                symbolic = t[Stage::Symbolic as usize],
                encode = t[Stage::Encode as usize],
                reduce = t[Stage::Reduce as usize],
                backsub = t[Stage::Backsub as usize],
                record = t[Stage::Record as usize],
                decode = t[Stage::Decode as usize],
                update = t[Stage::Update as usize],
            ),
        );
    }

    /// The lines, in the order written, and the error of the write to the
    /// sink that failed.
    pub(crate) fn finish(mut self) -> (String, Option<String>) {
        self.flush();
        (self.text, self.sink_error)
    }
}

/// The kind and the fields of `line`, a line `Report::write` wrote, the
/// one reader of its format: the word after the time, and the rest from
/// the space after that word, empty where the line has no field.
#[allow(
    clippy::expect_used,
    reason = "`Report::write` writes every line, a space after its time"
)]
fn split(line: &str) -> (&str, &str) {
    let (_, rest) = word(line);
    word(
        rest.strip_prefix(' ')
            .expect("`Report::write` puts a space after the time"),
    )
}

/// The number of a `run` or a `ran` line from its `fields` (`split`), and
/// the fields after it.
#[allow(
    clippy::expect_used,
    reason = "`Report::run` and `entry::report_ran` write every `run` and `ran` line, the u32 number first"
)]
fn numbered(fields: &str) -> (u32, &str) {
    let (digits, rest) = word(
        fields
            .strip_prefix(" number=")
            .expect("`Report::run` and `entry::report_ran` write the number first"),
    );
    let k = digits
        .parse()
        .expect("`Report::run` and `entry::report_ran` write the run's number as a u32");
    (k, rest)
}

/// `text` up to its first space, and the rest from that space on, empty
/// where `text` holds no space.
fn word(text: &str) -> (&str, &str) {
    text.split_at(text.find(' ').unwrap_or(text.len()))
}
