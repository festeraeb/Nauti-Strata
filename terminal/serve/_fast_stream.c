/* Optional CPython C-API accelerator for PolyStrata streaming SSE & plain-text fast paths.
 * Pure-Python fallback remains active whenever this module is absent or STRATA_FAST_STREAM=0.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static Py_ssize_t json_escaped_len(const unsigned char* src, Py_ssize_t len) {
    Py_ssize_t out = 0;
    for (Py_ssize_t i = 0; i < len; ++i) {
        const unsigned char c = src[i];
        if (c >= 0x20 && c != '"' && c != '\\') {
            out += 1;
        } else if (c == '"' || c == '\\' || c == '\b' || c == '\t' || c == '\n' || c == '\f' || c == '\r') {
            out += 2;
        } else {
            out += 6; /* \u00xx */
        }
    }
    return out;
}

static char* json_escape_write(const unsigned char* src, Py_ssize_t len, char* dst) {
    static const char hex[] = "0123456789abcdef";
    for (Py_ssize_t i = 0; i < len; ++i) {
        const unsigned char c = src[i];
        if (c >= 0x20 && c != '"' && c != '\\') {
            *dst++ = (char) c;
        } else if (c == '"') {
            *dst++ = '\\';
            *dst++ = '"';
        } else if (c == '\\') {
            *dst++ = '\\';
            *dst++ = '\\';
        } else if (c == '\b') {
            *dst++ = '\\';
            *dst++ = 'b';
        } else if (c == '\t') {
            *dst++ = '\\';
            *dst++ = 't';
        } else if (c == '\n') {
            *dst++ = '\\';
            *dst++ = 'n';
        } else if (c == '\f') {
            *dst++ = '\\';
            *dst++ = 'f';
        } else if (c == '\r') {
            *dst++ = '\\';
            *dst++ = 'r';
        } else {
            *dst++ = '\\';
            *dst++ = 'u';
            *dst++ = '0';
            *dst++ = '0';
            *dst++ = hex[(c >> 4) & 0x0F];
            *dst++ = hex[c & 0x0F];
        }
    }
    return dst;
}

static PyObject* py_json_escape_bytes(PyObject* self, PyObject* arg) {
    (void) self;
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "expected str");
        return NULL;
    }
    Py_ssize_t len = 0;
    const char* utf8 = PyUnicode_AsUTF8AndSize(arg, &len);
    if (!utf8) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    Py_ssize_t esc_len = 0;
    if (len >= 128) {
        Py_BEGIN_ALLOW_THREADS
        esc_len = json_escaped_len((const unsigned char*) utf8, len);
        Py_END_ALLOW_THREADS
    } else {
        esc_len = json_escaped_len((const unsigned char*) utf8, len);
    }
    PyObject* out = PyBytes_FromStringAndSize(NULL, esc_len + 2);
    if (!out) return NULL;
    char* dst = PyBytes_AS_STRING(out);
    dst[0] = '"';
    if (len >= 128) {
        Py_BEGIN_ALLOW_THREADS
        char* end = json_escape_write((const unsigned char*) utf8, len, dst + 1);
        *end = '"';
        Py_END_ALLOW_THREADS
    } else {
        char* end = json_escape_write((const unsigned char*) utf8, len, dst + 1);
        *end = '"';
    }
    return out;
}

static PyObject* py_sse_delta_frame(PyObject* self, PyObject* args) {
    (void) self;
    Py_buffer prefix, suffix;
    PyObject* text_obj = NULL;
    if (!PyArg_ParseTuple(args, "y*Uy*", &prefix, &text_obj, &suffix)) {
        return NULL;
    }
    Py_ssize_t len = 0;
    const char* utf8 = PyUnicode_AsUTF8AndSize(text_obj, &len);
    if (!utf8) {
        PyErr_Clear();
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        Py_RETURN_NONE;
    }
    Py_ssize_t esc_len = 0;
    if (len >= 128) {
        Py_BEGIN_ALLOW_THREADS
        esc_len = json_escaped_len((const unsigned char*) utf8, len);
        Py_END_ALLOW_THREADS
    } else {
        esc_len = json_escaped_len((const unsigned char*) utf8, len);
    }
    const Py_ssize_t total = prefix.len + 1 + esc_len + 1 + suffix.len;
    PyObject* out = PyBytes_FromStringAndSize(NULL, total);
    if (!out) {
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        return NULL;
    }
    char* dst = PyBytes_AS_STRING(out);
    if (len >= 128) {
        Py_BEGIN_ALLOW_THREADS
        memcpy(dst, prefix.buf, (size_t) prefix.len);
        char* p = dst + prefix.len;
        *p++ = '"';
        p = json_escape_write((const unsigned char*) utf8, len, p);
        *p++ = '"';
        memcpy(p, suffix.buf, (size_t) suffix.len);
        Py_END_ALLOW_THREADS
    } else {
        memcpy(dst, prefix.buf, (size_t) prefix.len);
        char* p = dst + prefix.len;
        *p++ = '"';
        p = json_escape_write((const unsigned char*) utf8, len, p);
        *p++ = '"';
        memcpy(p, suffix.buf, (size_t) suffix.len);
    }
    PyBuffer_Release(&prefix);
    PyBuffer_Release(&suffix);
    return out;
}

typedef struct {
    PyObject* obj;
    const char* ptr;
    Py_ssize_t len;
    Py_ssize_t esc_len;
} TokSpan;

/* Process a batch of token IDs through Detokenizer-table + plain-text guard + stop-char guard +
 * ToolMarkupHold backtick guard + RFC-8259 JSON SSE framing with GIL released.
 * Returns (sse_bytes, consumed_count, joined_plain_str) or None if the very first token needs slow path.
 */
static PyObject* py_feed_tokens_plain_sse(PyObject* self, PyObject* args) {
    (void) self;
    PyObject* ids_obj = NULL;
    PyObject* table_obj = NULL;
    Py_buffer prefix, suffix, stop_chars;
    int check_nl_bt = 1;
    if (!PyArg_ParseTuple(args, "OOy*y*y*|p", &ids_obj, &table_obj, &prefix, &suffix, &stop_chars, &check_nl_bt)) {
        return NULL;
    }
    if (!PyList_Check(table_obj)) {
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        PyErr_SetString(PyExc_TypeError, "token_table must be a list");
        return NULL;
    }
    PyObject* seq = PySequence_Fast(ids_obj, "ids must be a sequence");
    if (!seq) {
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        return NULL;
    }
    const Py_ssize_t n_ids = PySequence_Fast_GET_SIZE(seq);
    const Py_ssize_t table_len = PyList_GET_SIZE(table_obj);
    if (n_ids <= 0) {
        Py_DECREF(seq);
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        PyObject* empty_b = PyBytes_FromStringAndSize("", 0);
        PyObject* empty_s = PyUnicode_FromStringAndSize("", 0);
        PyObject* zero = PyLong_FromSsize_t(0);
        PyObject* tup = PyTuple_Pack(3, empty_b, zero, empty_s);
        Py_XDECREF(empty_b);
        Py_XDECREF(zero);
        Py_XDECREF(empty_s);
        return tup;
    }

    TokSpan stack_spans[64];
    TokSpan* spans = n_ids <= 64 ? stack_spans : (TokSpan*) PyMem_Malloc((size_t) n_ids * sizeof(TokSpan));
    if (!spans) {
        Py_DECREF(seq);
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        return PyErr_NoMemory();
    }

    PyObject** id_items = PySequence_Fast_ITEMS(seq);
    PyObject** tbl_items = ((PyListObject*) table_obj)->ob_item;
    Py_ssize_t prep_n = 0;
    for (Py_ssize_t i = 0; i < n_ids; ++i) {
        PyObject* item = id_items[i];
        if (!PyLong_Check(item)) break;
        Py_ssize_t tid = PyLong_AsSsize_t(item);
        if (tid < 0 || tid >= table_len) {
            if (PyErr_Occurred()) PyErr_Clear();
            break;
        }
        PyObject* s = tbl_items[tid];
        if (s == NULL || s == Py_None || !PyUnicode_CheckExact(s)) break;
        Py_ssize_t slen = 0;
        const char* sptr = PyUnicode_AsUTF8AndSize(s, &slen);
        if (!sptr) {
            PyErr_Clear();
            break;
        }
        Py_INCREF(s);
        spans[prep_n].obj = s;
        spans[prep_n].ptr = sptr;
        spans[prep_n].len = slen;
        spans[prep_n].esc_len = 0;
        ++prep_n;
    }
    Py_DECREF(seq);

    if (prep_n == 0) {
        if (spans != stack_spans) PyMem_Free(spans);
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        Py_RETURN_NONE;
    }

    uint8_t stop_map[256];
    memset(stop_map, 0, sizeof(stop_map));
    int has_stops = stop_chars.len > 0;
    if (has_stops) {
        const uint8_t* sc = (const uint8_t*) stop_chars.buf;
        for (Py_ssize_t k = 0; k < stop_chars.len; ++k) {
            stop_map[sc[k]] = 1;
            if (sc[k] >= 0x80) {
                /* Non-ASCII stop char: mark all high bytes as potential trigger */
                for (int b = 0x80; b < 256; ++b) stop_map[b] = 1;
                break;
            }
        }
    }

    Py_ssize_t consumed = 0;
    Py_ssize_t total_raw_bytes = 0;
    Py_ssize_t total_sse_bytes = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < prep_n; ++i) {
        const unsigned char* p = (const unsigned char*) spans[i].ptr;
        const Py_ssize_t len = spans[i].len;
        int ok = 1;
        Py_ssize_t esc_len = 0;
        for (Py_ssize_t j = 0; j < len; ++j) {
            const unsigned char c = p[j];
            if (c == '<') {
                ok = 0;
                break;
            }
            if (check_nl_bt && (c == '\n' || c == '`')) {
                ok = 0;
                break;
            }
            if (has_stops && stop_map[c]) {
                ok = 0;
                break;
            }
            if (c >= 0x20 && c != '"' && c != '\\') {
                esc_len += 1;
            } else if (c == '"' || c == '\\' || c == '\b' || c == '\t' || c == '\n' || c == '\f' || c == '\r') {
                esc_len += 2;
            } else {
                esc_len += 6;
            }
        }
        if (!ok) break;
        spans[i].esc_len = esc_len;
        total_raw_bytes += len;
        if (len > 0) {
            total_sse_bytes += prefix.len + 1 + esc_len + 1 + suffix.len;
        }
        ++consumed;
    }
    Py_END_ALLOW_THREADS

    if (consumed == 0) {
        for (Py_ssize_t i = 0; i < prep_n; ++i) Py_DECREF(spans[i].obj);
        if (spans != stack_spans) PyMem_Free(spans);
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        Py_RETURN_NONE;
    }

    PyObject* sse_bytes = PyBytes_FromStringAndSize(NULL, total_sse_bytes);
    char* raw_tmp = total_raw_bytes > 0 ? (char*) PyMem_Malloc((size_t) total_raw_bytes) : NULL;
    if (!sse_bytes || (total_raw_bytes > 0 && !raw_tmp)) {
        Py_XDECREF(sse_bytes);
        if (raw_tmp) PyMem_Free(raw_tmp);
        for (Py_ssize_t i = 0; i < prep_n; ++i) Py_DECREF(spans[i].obj);
        if (spans != stack_spans) PyMem_Free(spans);
        PyBuffer_Release(&prefix);
        PyBuffer_Release(&suffix);
        PyBuffer_Release(&stop_chars);
        return PyErr_NoMemory();
    }

    char* sse_dst = PyBytes_AS_STRING(sse_bytes);
    Py_BEGIN_ALLOW_THREADS
    char* raw_dst = raw_tmp;
    for (Py_ssize_t i = 0; i < consumed; ++i) {
        const Py_ssize_t len = spans[i].len;
        if (len > 0) {
            memcpy(raw_dst, spans[i].ptr, (size_t) len);
            raw_dst += len;
            memcpy(sse_dst, prefix.buf, (size_t) prefix.len);
            sse_dst += prefix.len;
            *sse_dst++ = '"';
            sse_dst = json_escape_write((const unsigned char*) spans[i].ptr, len, sse_dst);
            *sse_dst++ = '"';
            memcpy(sse_dst, suffix.buf, (size_t) suffix.len);
            sse_dst += suffix.len;
        }
    }
    Py_END_ALLOW_THREADS

    PyObject* joined = total_raw_bytes > 0 ? PyUnicode_FromStringAndSize(raw_tmp, total_raw_bytes)
                                           : PyUnicode_FromStringAndSize("", 0);
    if (raw_tmp) PyMem_Free(raw_tmp);
    for (Py_ssize_t i = 0; i < prep_n; ++i) Py_DECREF(spans[i].obj);
    if (spans != stack_spans) PyMem_Free(spans);
    PyBuffer_Release(&prefix);
    PyBuffer_Release(&suffix);
    PyBuffer_Release(&stop_chars);

    if (!joined) {
        Py_DECREF(sse_bytes);
        return NULL;
    }
    PyObject* n_obj = PyLong_FromSsize_t(consumed);
    if (!n_obj) {
        Py_DECREF(sse_bytes);
        Py_DECREF(joined);
        return NULL;
    }
    PyObject* res = PyTuple_Pack(3, sse_bytes, n_obj, joined);
    Py_DECREF(sse_bytes);
    Py_DECREF(n_obj);
    Py_DECREF(joined);
    return res;
}

static PyMethodDef FastStreamMethods[] = {
    {"json_escape_bytes", py_json_escape_bytes, METH_O, "RFC-8259 UTF-8 JSON string literal as bytes."},
    {"sse_delta_frame", py_sse_delta_frame, METH_VARARGS, "Assemble one SSE delta JSON frame as bytes."},
    {"feed_tokens_plain_sse", py_feed_tokens_plain_sse, METH_VARARGS, "Batch-process plain tokens to SSE bytes with GIL released."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fast_stream_module = {
    PyModuleDef_HEAD_INIT,
    "_fast_stream",
    "Optional GIL-releasing C accelerator for PolyStrata streaming SSE and token pipelines.",
    -1,
    FastStreamMethods
};

PyMODINIT_FUNC PyInit__fast_stream(void) {
    return PyModule_Create(&fast_stream_module);
}
