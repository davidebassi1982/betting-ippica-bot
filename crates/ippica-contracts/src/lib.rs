//! Crate passivo di contratti condivisi tra l'eseguibile host e tutte le DLL.
//! Non contiene I/O di rete, accesso al database né logica di interfaccia grafica.

pub mod archive_wfo;
pub mod domain;
pub mod ffi;
pub mod math_utils;
pub mod prediction;
pub mod real_bets;
pub mod text_utils;

pub use archive_wfo::*;
pub use domain::*;
pub use ffi::*;
pub use math_utils::*;
pub use prediction::*;
pub use real_bets::*;
pub use text_utils::*;
