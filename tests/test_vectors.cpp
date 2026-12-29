// CPU-only correctness check against known SHA-256 test vectors. Compiled
// and run as part of `ctest`, including in CI (which has no GPU) -- this is
// what gives the build pipeline a real, executed correctness signal even
// where no CUDA device is present. GPU-side correctness is additionally
// checked at runtime via `--selftest`, which requires an actual GPU.
#include "sha256_cpu.hpp"
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void check(const std::string& input, const std::string& expected_hex) {
    std::string got = sha256_cpu::to_hex(sha256_cpu::hash(input));
    if (got != expected_hex) {
        std::cerr << "FAIL: SHA256(\"" << input << "\")\n"
                  << "  expected: " << expected_hex << "\n"
                  << "  got     : " << got << "\n";
        ++failures;
    } else {
        std::cout << "PASS: SHA256(\"" << input << "\") = " << got << "\n";
    }
}

void check_hex_roundtrip() {
    // hex_to_words must invert to_hex's byte order for a digest used as a
    // search target: converting a known digest to words and formatting those
    // words back out (big-endian, 4 bytes per word) must reproduce the
    // original hex string exactly.
    std::string digest_hex = sha256_cpu::to_hex(sha256_cpu::hash("abc"));
    auto words = sha256_cpu::hex_to_words(digest_hex);
    char buf[65];
    for (int w = 0; w < 8; ++w) {
        std::snprintf(buf + w * 8, 9, "%08x", words[w]);
    }
    std::string roundtrip(buf, 64);
    if (roundtrip != digest_hex) {
        std::cerr << "FAIL: hex_to_words/to_hex round trip\n"
                  << "  expected: " << digest_hex << "\n"
                  << "  got     : " << roundtrip << "\n";
        ++failures;
    } else {
        std::cout << "PASS: hex_to_words/to_hex round trip\n";
    }
}

void check_validation() {
    if (!sha256_cpu::is_valid_hex_digest(std::string(64, 'a'))) {
        std::cerr << "FAIL: 64 hex chars should be valid\n";
        ++failures;
    } else {
        std::cout << "PASS: 64 hex chars accepted\n";
    }
    if (sha256_cpu::is_valid_hex_digest(std::string(63, 'a'))) {
        std::cerr << "FAIL: 63 hex chars should be rejected\n";
        ++failures;
    } else {
        std::cout << "PASS: 63 hex chars rejected\n";
    }
    if (sha256_cpu::is_valid_hex_digest(std::string(64, 'g'))) {
        std::cerr << "FAIL: non-hex characters should be rejected\n";
        ++failures;
    } else {
        std::cout << "PASS: non-hex characters rejected\n";
    }
}

} // namespace

int main() {
    // FIPS 180-4 / widely-cited standard test vectors, each independently
    // verified by executing this exact implementation before being committed
    // here (see project history / README) rather than copied from memory.
    check("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check("hello", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");
    check("00000", "e7042ac7d09c7bc41c8cfa5749e41858f6980643bc0db1a83cc793d3e24d3f77");
    // NIST two-block vector (448-bit message), exercises the multi-block path.
    check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    check_hex_roundtrip();
    check_validation();

    if (failures > 0) {
        std::cerr << failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All checks passed.\n";
    return 0;
}
