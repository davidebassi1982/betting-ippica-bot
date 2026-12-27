//! Esportazioni C-ABI della DLL `ippica_parser.dll`.

mod partenti_detail;
mod partenti_index;
mod prestazioni;
mod risultati_detail;
mod risultati_index;
mod statistiche;

use ippica_contracts::{
    free_ffi_buffer, pack_ffi_result, unpack_ffi_input, FfiBuffer, ParseIndexRequest,
    ParseMeetingRequest, ParsePrestazioniRequest, ParseStatisticheRequest,
};

/// Esegue il parsing dell'indice `/partenti` restituendo l'elenco delle riunioni.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi per `ParseIndexRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_partenti_index(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: ParseIndexRequest = unsafe { unpack_ffi_input(ptr, len)? };
        partenti_index::parse_partenti_index(&req.html, &req.base_url)
    })();
    pack_ffi_result(res)
}

/// Esegue il parsing di una pagina riunione `/partenti/...`.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi per `ParseMeetingRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_meeting_partenti(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: ParseMeetingRequest = unsafe { unpack_ffi_input(ptr, len)? };
        partenti_detail::parse_meeting_partenti_page(&req.html, &req.base_url, &req.meeting)
    })();
    pack_ffi_result(res)
}

/// Esegue il parsing dell'indice `/risultati` o dell'archivio `/risultati/{data}`.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi per `ParseIndexRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_risultati_index(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: ParseIndexRequest = unsafe { unpack_ffi_input(ptr, len)? };
        risultati_index::parse_risultati_index(&req.html, &req.base_url)
    })();
    pack_ffi_result(res)
}

/// Esegue il parsing di una pagina riunione `/risultati/...` estraendo quote ed esiti.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi per `ParseMeetingRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_meeting_risultati(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: ParseMeetingRequest = unsafe { unpack_ffi_input(ptr, len)? };
        risultati_detail::parse_meeting_risultati_page(&req.html, &req.base_url, &req.meeting)
    })();
    pack_ffi_result(res)
}

/// Esegue il parsing della pagina `/prestazioni/` di un cavallo.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi per `ParsePrestazioniRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_prestazioni(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: ParsePrestazioniRequest = unsafe { unpack_ffi_input(ptr, len)? };
        prestazioni::parse_prestazioni_page(&req.html, &req.horse_id, req.discipline)
    })();
    pack_ffi_result(res)
}

/// Esegue il parsing della pagina `/statistiche/` di driver, fantino o allenatore.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi per `ParseStatisticheRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_statistiche(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: ParseStatisticheRequest = unsafe { unpack_ffi_input(ptr, len)? };
        statistiche::parse_statistiche_page(&req.html, &req.role, req.discipline, &req.slug)
    })();
    pack_ffi_result(res)
}

/// Libera un `FfiBuffer` allocato da `ippica_parser.dll`.
///
/// # Safety
/// Deve essere invocata una sola volta per ogni buffer restituito da questa DLL.
#[no_mangle]
pub unsafe extern "C" fn ippica_parser_free(buf: FfiBuffer) {
    unsafe { free_ffi_buffer(buf) };
}
