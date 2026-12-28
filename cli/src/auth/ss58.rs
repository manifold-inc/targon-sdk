//! ss58 addresses as Bittensor encodes them: prefix 42, 32-byte public key and
//! a two-byte blake2b-512 checksum.

use blake2::digest::consts::U64;
use blake2::{Blake2b, Digest};

/// Bittensor's ss58 network prefix.
pub const PREFIX: u16 = 42;

const PRE: &[u8] = b"SS58PRE";
const CHECKSUM_LEN: usize = 2;
const KEY_LEN: usize = 32;

type Blake2b512 = Blake2b<U64>;

#[derive(Debug, thiserror::Error)]
pub enum Ss58Error {
    #[error("'{0}' is not a valid ss58 address")]
    Invalid(String),
    #[error("'{0}' is not a Bittensor address (ss58 prefix 42)")]
    WrongNetwork(String),
    #[error("'{0}' does not encode a 32-byte hotkey public key")]
    WrongLength(String),
}

pub fn encode(public_key: &[u8; KEY_LEN]) -> String {
    let mut data = Vec::with_capacity(1 + KEY_LEN + CHECKSUM_LEN);
    data.push(PREFIX as u8);
    data.extend_from_slice(public_key);
    let checksum = checksum(&data);
    data.extend_from_slice(&checksum[..CHECKSUM_LEN]);
    bs58::encode(data).into_string()
}

pub fn decode(address: &str) -> Result<[u8; KEY_LEN], Ss58Error> {
    let raw = bs58::decode(address)
        .into_vec()
        .map_err(|_| Ss58Error::Invalid(address.to_string()))?;

    let prefix_len = match raw.first() {
        Some(first) if *first < 64 => 1,
        Some(_) => return Err(Ss58Error::WrongNetwork(address.to_string())),
        None => return Err(Ss58Error::Invalid(address.to_string())),
    };
    if raw[0] != PREFIX as u8 {
        return Err(Ss58Error::WrongNetwork(address.to_string()));
    }
    if raw.len() != prefix_len + KEY_LEN + CHECKSUM_LEN {
        return Err(Ss58Error::WrongLength(address.to_string()));
    }

    let (body, expected) = raw.split_at(prefix_len + KEY_LEN);
    if checksum(body)[..CHECKSUM_LEN] != expected[..] {
        return Err(Ss58Error::Invalid(address.to_string()));
    }

    let mut public_key = [0u8; KEY_LEN];
    public_key.copy_from_slice(&body[prefix_len..]);
    Ok(public_key)
}

fn checksum(data: &[u8]) -> [u8; 64] {
    let mut hasher = Blake2b512::new();
    hasher.update(PRE);
    hasher.update(data);
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_public_key() {
        let key = [7u8; KEY_LEN];
        let encoded = encode(&key);
        assert_eq!(decode(&encoded).unwrap(), key);
    }

    #[test]
    fn rejects_malformed_addresses() {
        assert!(decode("").is_err());
        assert!(decode("0OIl").is_err());
        assert!(decode("5GrwvaEF").is_err());
        assert!(decode(&bs58::encode([0u8; 35]).into_string()).is_err());

        let mut raw = bs58::decode(encode(&[3u8; KEY_LEN])).into_vec().unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        assert!(decode(&bs58::encode(raw).into_string()).is_err());
    }
}
