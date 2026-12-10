//! Zero-copy GGUF v2/v3 binary parser over `mmap` slices.
//!
//! Reads header, metadata KV pairs, and tensor directory directly from mapped bytes
//! without copying model weights into heap memory.

use std::collections::HashMap;
use std::fmt;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug)]
pub enum GgufError {
    BadMagic,
    UnsupportedVersion(u32),
    UnexpectedEof,
    InvalidUtf8,
    UnknownValueType(u32),
    /// A value the file states that cannot be right (a count larger than the
    /// bytes left could hold, an alignment that is not a power of two ...).
    Invalid(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::BadMagic => write!(f, "invalid GGUF magic header"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            GgufError::UnexpectedEof => write!(f, "unexpected EOF while parsing GGUF"),
            GgufError::InvalidUtf8 => write!(f, "invalid UTF-8 string in GGUF"),
            GgufError::UnknownValueType(t) => write!(f, "unknown GGUF metadata value type: {t}"),
            GgufError::Invalid(what) => write!(f, "{what}"),
        }
    }
}

/// How deep arrays may nest: an array of arrays, but not of arrays of arrays.
const MAX_ARRAY_DEPTH: usize = 2;
/// The most dimensions a tensor may have (GGML's own limit).
const MAX_DIMS: usize = 4;
/// Value types (`general.alignment`'s and the arrays' element types).
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

/// Bytes one element of type `t` takes in the file at least (`None` for an unknown type).
fn min_size(t: u32) -> Option<usize> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        TYPE_STRING => 8,     // its length
        TYPE_ARRAY => 4 + 8, // its element type and length
        _ => return None,
    })
}

fn to_usize(v: u64, what: &str) -> Result<usize, GgufError> {
    usize::try_from(v).map_err(|_| GgufError::Invalid(format!("{what} {v} is too large")))
}

impl std::error::Error for GgufError {}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    /// An array of strings or of arrays.
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
    /// An array of numbers or booleans, kept as the file's little-endian
    /// bytes (one element's size each); `elem_type` is their GGUF type. Read
    /// them with [`GgufValue::numbers`].
    Numbers { elem_type: u32, raw: Vec<u8> },
}

/// One number of GGUF type `t` from its little-endian bytes (`b` is its size).
fn number(t: u32, b: &[u8]) -> GgufValue {
    let mut c = Cursor::new(b);
    c.read_value(t, 0).unwrap_or(GgufValue::U8(0))
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Any integer value that fits a `usize` (GGUF writers pick different widths for the same key).
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U8(v) => Some(*v as usize),
            Self::U16(v) => Some(*v as usize),
            Self::U32(v) => Some(*v as usize),
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I8(v) => usize::try_from(*v).ok(),
            Self::I16(v) => usize::try_from(*v).ok(),
            Self::I32(v) => usize::try_from(*v).ok(),
            Self::I64(v) => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// An array of strings or arrays (an array of numbers is [`GgufValue::numbers`]).
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    /// The elements of an array of numbers or booleans, one value each.
    pub fn numbers(&self) -> Option<impl Iterator<Item = GgufValue> + '_> {
        match self {
            Self::Numbers { elem_type, raw } => {
                let (t, size) = (*elem_type, min_size(*elem_type)?);
                Some(raw.chunks_exact(size).map(move |b| number(t, b)))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

impl GgufHeader {
    /// Parse GGUF v2/v3 metadata and tensor table from a byte slice (e.g. `MappedWeights::as_bytes()`).
    pub fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic);
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = to_usize(cur.read_u64()?, "tensor count")?;
        let metadata_kv_count = to_usize(cur.read_u64()?, "metadata count")?;
        // A key/value pair takes at least 13 bytes (key length, type, one byte
        // of value), a tensor entry 24 (name length, dimensions, type, offset).
        cur.room_for(metadata_kv_count, 13, "metadata entries")?;
        cur.room_for(tensor_count, 24, "tensors")?;

        let mut metadata = HashMap::new();
        for _ in 0..metadata_kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype, 0)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims > MAX_DIMS {
                return Err(GgufError::Invalid(format!("tensor {name} has {n_dims} dimensions (at most {MAX_DIMS})")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => match v.as_u32().map(|a| a as usize) {
                Some(a) if a.is_power_of_two() => a,
                _ => return Err(GgufError::Invalid(format!("general.alignment {v:?} is not a power of two"))),
            },
        };

        let data_offset = cur
            .pos
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| GgufError::Invalid("the data offset is too large".into()))?;

        Ok(Self {
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Return a zero-copy byte slice pointing directly to a tensor's raw weights inside `bytes`.
    pub fn tensor_slice<'a>(&self, bytes: &'a [u8], name: &str, byte_len: usize) -> Option<&'a [u8]> {
        let info = self.tensors.get(name)?;
        let start = self.data_offset.checked_add(usize::try_from(info.offset).ok()?)?;
        let end = start.checked_add(byte_len)?;
        bytes.get(start..end)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata.get("general.architecture")?.as_str()
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or(GgufError::UnexpectedEof)?;
        let slice = self.bytes.get(self.pos..end).ok_or(GgufError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    /// An error unless `count` items of at least `size` bytes each fit in the bytes left.
    fn room_for(&self, count: usize, size: usize, what: &str) -> Result<(), GgufError> {
        let left = self.bytes.len() - self.pos;
        if count.checked_mul(size).is_none_or(|n| n > left) {
            return Err(GgufError::Invalid(format!("{count} {what} cannot fit in the {left} bytes left")));
        }
        Ok(())
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len = self.read_u64()?;
        let raw = self.read_bytes(usize::try_from(len).map_err(|_| GgufError::UnexpectedEof)?)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_string())
            .map_err(|_| GgufError::InvalidUtf8)
    }

    /// A value of type `vtype`; `depth` is how many arrays it is inside.
    fn read_value(&mut self, vtype: u32, depth: usize) -> Result<GgufValue, GgufError> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            TYPE_ARRAY => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::Invalid(format!("arrays nested more than {MAX_ARRAY_DEPTH} deep")));
                }
                let elem_type = self.read_u32()?;
                let len = to_usize(self.read_u64()?, "array length")?;
                let size = min_size(elem_type).ok_or(GgufError::UnknownValueType(elem_type))?;
                self.room_for(len, size, "array elements")?;
                if elem_type != TYPE_STRING && elem_type != TYPE_ARRAY {
                    // Numbers: kept as their bytes (`size` each, `len` of them fit).
                    let raw = self.read_bytes(len * size)?.to_vec();
                    return Ok(GgufValue::Numbers { elem_type, raw });
                }
                let mut out = Vec::new();
                for _ in 0..len {
                    out.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(out))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3_zero_copy() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV

        // Metadata: general.architecture = "qwen3"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // String
        push_str(&mut buf, "qwen3");

        // Tensor: "blk.0.attn_norm.weight", dims=[4], type=F32(0), offset=0
        push_str(&mut buf, "blk.0.attn_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims=1
        buf.extend_from_slice(&4u64.to_le_bytes()); // dim[0]=4
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset=0

        // Pad to 32-byte alignment
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        // Payload: 4 f32 weights
        for w in [1.0f32, 2.0, 3.0, 4.0] {
            buf.extend_from_slice(&w.to_le_bytes());
        }

        let hdr = GgufHeader::parse(&buf).unwrap();
        assert_eq!(hdr.version, 3);
        assert_eq!(hdr.architecture(), Some("qwen3"));
        let slice = hdr.tensor_slice(&buf, "blk.0.attn_norm.weight", 16).unwrap();
        let vals: Vec<f32> = slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// A header with no tensors and one metadata entry `key` of type `vtype`, then `value`.
    fn one_entry(tensors: u64, kvs: u64, key: &str, vtype: u32, value: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&tensors.to_le_bytes());
        buf.extend_from_slice(&kvs.to_le_bytes());
        push_str(&mut buf, key);
        buf.extend_from_slice(&vtype.to_le_bytes());
        buf.extend_from_slice(value);
        buf
    }

    fn array_head(elem_type: u32, len: u64) -> Vec<u8> {
        let mut v = elem_type.to_le_bytes().to_vec();
        v.extend_from_slice(&len.to_le_bytes());
        v
    }

    fn invalid(buf: &[u8]) -> String {
        match GgufHeader::parse(buf) {
            Ok(_) => panic!("parsed"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn refuses_a_bad_alignment() {
        for a in [0u32, 3, 48] {
            let e = invalid(&one_entry(0, 1, "general.alignment", 4, &a.to_le_bytes()));
            assert!(e.contains("not a power of two"), "{a}: {e}");
        }
        let h = GgufHeader::parse(&one_entry(0, 1, "general.alignment", 4, &64u32.to_le_bytes())).unwrap();
        assert_eq!(h.data_offset % 64, 0);
    }

    #[test]
    fn refuses_counts_the_file_cannot_hold() {
        let e = invalid(&one_entry(u64::MAX, 1, "a", 4, &1u32.to_le_bytes()));
        assert!(e.contains("cannot fit"), "{e}");
        let e = invalid(&one_entry(0, 1 << 40, "a", 4, &1u32.to_le_bytes()));
        assert!(e.contains("cannot fit"), "{e}");
        // An array longer than the bytes left, of 1-byte and of string elements.
        for t in [0u32, TYPE_STRING, TYPE_ARRAY] {
            let e = invalid(&one_entry(0, 1, "a", TYPE_ARRAY, &array_head(t, 1 << 40)));
            assert!(e.contains("cannot fit"), "{t}: {e}");
        }
        assert!(matches!(GgufHeader::parse(&one_entry(0, 1, "a", TYPE_ARRAY, &array_head(99, 1))), Err(GgufError::UnknownValueType(99))));
    }

    #[test]
    fn refuses_arrays_nested_deep() {
        // An array of arrays is fine; one more level is not.
        let mut v = array_head(TYPE_ARRAY, 1);
        v.extend(array_head(4, 1));
        v.extend_from_slice(&7u32.to_le_bytes());
        let h = GgufHeader::parse(&one_entry(0, 1, "a", TYPE_ARRAY, &v)).unwrap();
        let inner = &h.metadata["a"].as_array().unwrap()[0];
        assert_eq!(inner.numbers().unwrap().map(|n| n.as_u32()).collect::<Vec<_>>(), [Some(7)]);
        // A million levels: an error, not a stack overflow.
        let mut deep = Vec::new();
        for _ in 0..1_000_000 {
            deep.extend(array_head(TYPE_ARRAY, 1));
        }
        let e = invalid(&one_entry(0, 1, "a", TYPE_ARRAY, &deep));
        assert!(e.contains("nested"), "{e}");
    }

    #[test]
    fn numeric_arrays_take_their_own_size_in_memory() {
        let n = 1 << 20;
        let mut v = array_head(0, n);
        v.extend((0..n).map(|i| i as u8));
        let h = GgufHeader::parse(&one_entry(0, 1, "a", TYPE_ARRAY, &v)).unwrap();
        match &h.metadata["a"] {
            GgufValue::Numbers { elem_type: 0, raw } => assert_eq!(raw.len(), n as usize),
            other => panic!("{other:?}"),
        }
        let mut v = array_head(5, 3);
        for x in [-1i32, 0, 6] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        let h = GgufHeader::parse(&one_entry(0, 1, "a", TYPE_ARRAY, &v)).unwrap();
        let got: Vec<i32> = h.metadata["a"].numbers().unwrap().map(|n| if let GgufValue::I32(x) = n { x } else { 99 }).collect();
        assert_eq!(got, [-1, 0, 6]);
    }

    #[test]
    fn refuses_too_many_dimensions() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut buf, "t");
        buf.extend_from_slice(&u32::MAX.to_le_bytes());
        buf.extend_from_slice(&[0; 64]);
        assert!(invalid(&buf).contains("dimensions"));
    }
}
