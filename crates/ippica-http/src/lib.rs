//! Esportazioni C-ABI della DLL `ippica_http.dll`.

mod client;

use ippica_contracts::{
    free_ffi_buffer, pack_ffi_result, unpack_ffi_input, FfiBuffer, HttpBatchRequest,
};

/// Scarica un batch di URL HTML in parallelo e restituisce il risultato in un buffer JSON FFI.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `HttpBatchRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_http_fetch_batch(ptr: *const u8, len: usize) -> FfiBuffer {
    let result = (|| {
        let req: HttpBatchRequest = unsafe { unpack_ffi_input(ptr, len)? };
        client::execute_batch(&req)
    })();
    pack_ffi_result(result)
}

/// Libera un `FfiBuffer` allocato da `ippica_http.dll`.
///
/// # Safety
/// Deve essere invocata una sola volta per ogni buffer restituito da questa DLL.
#[no_mangle]
pub unsafe extern "C" fn ippica_http_free(buf: FfiBuffer) {
    unsafe { free_ffi_buffer(buf) };
}
