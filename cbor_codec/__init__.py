"""CBOR codec (RFC 8949)."""

from .cbor_codec import Tag, decode, decode_cbor, encode, encode_cbor

__all__ = ["Tag", "encode", "decode", "encode_cbor", "decode_cbor"]
