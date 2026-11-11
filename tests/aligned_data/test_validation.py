"""Bounded checksum reuse must still observe source changes."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aligned_data.config import (
    sha256, validation_session, validate_aggregation_device,
    validate_config, validate_teacher_batch_size,
)


class ValidationSessionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="validation-session-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.bin"
        self.source.write_bytes(b"first")

    @contextmanager
    def count_reads(self):
        original, reads = Path.open, []
        def opened(path, mode="r", *args, **kwargs):
            if path == self.source and mode == "rb":
                reads.append(path)
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, "open", opened):
            yield reads

    def test_aliases_and_nested_calls_read_once_but_new_session_reads_again(self):
        alias = self.root / "alias.bin"
        alias.symlink_to(self.source)
        with self.count_reads() as reads, patch("aligned_data.config.time.time_ns",
                return_value=self.source.stat().st_ctime_ns + 2_000_000_000):
            with validation_session():
                first = sha256(self.source)
                with validation_session():
                    self.assertEqual(sha256(alias), first)
                self.assertEqual(sha256(self.source), first)
            self.assertEqual(len(reads), 1)
            with validation_session():
                self.assertEqual(sha256(self.source), first)
            self.assertEqual(len(reads), 2)
            sha256(self.source)
            sha256(self.source)
            self.assertEqual(len(reads), 4)

    def test_recent_files_and_future_timestamps_are_read_each_time(self):
        timestamp = self.source.stat().st_ctime_ns
        with self.count_reads() as reads, validation_session():
            for now in (timestamp - 1, timestamp, timestamp + 999_999_999):
                with patch("aligned_data.config.time.time_ns", return_value=now):
                    sha256(self.source)
            self.assertEqual(len(reads), 3)

    def test_same_size_edit_with_restored_mtime_is_rehashed(self):
        stat = self.source.stat()
        with validation_session():
            first = sha256(self.source)
            self.source.write_bytes(b"other")
            os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            second = sha256(self.source)
        self.assertNotEqual(first, second)
        self.assertEqual(second, hashlib.sha256(b"other").hexdigest())

    def test_recent_change_discards_an_existing_memo_entry(self):
        timestamp = self.source.stat().st_ctime_ns
        with self.count_reads() as reads, validation_session():
            with patch("aligned_data.config.time.time_ns", return_value=timestamp + 2_000_000_000):
                first = sha256(self.source)
                self.assertEqual(sha256(self.source), first)
                self.assertEqual(len(reads), 1)
            self.source.write_bytes(b"other")
            timestamp = self.source.stat().st_ctime_ns
            with patch("aligned_data.config.time.time_ns", return_value=timestamp):
                second = sha256(self.source)
            self.assertNotEqual(first, second)
            with patch("aligned_data.config.time.time_ns", return_value=timestamp + 2_000_000_000):
                self.assertEqual(sha256(self.source), second)
                self.assertEqual(sha256(self.source), second)
            self.assertEqual(len(reads), 3)

    def test_replacement_with_restored_mtime_is_rehashed(self):
        stat = self.source.stat()
        replacement = self.root / "replacement.bin"
        with validation_session():
            first = sha256(self.source)
            replacement.write_bytes(b"other")
            os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            replacement.replace(self.source)
            self.assertNotEqual(sha256(self.source), first)

    def test_replacement_during_read_fails_and_is_not_memoized(self):
        source, replacement, original = self.source, self.root / "new.bin", Path.open
        replacement.write_bytes(b"other")
        class ReplacingReader:
            def __init__(self, stream):
                self.stream, self.replaced = stream, False
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return self.stream.__exit__(*args)
            def read(self, size):
                data = self.stream.read(size)
                if not self.replaced:
                    replacement.replace(source)
                    self.replaced = True
                return data
        def opened(path, mode="r", *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            return ReplacingReader(stream) if path == source and mode == "rb" else stream
        with validation_session():
            with patch.object(Path, "open", opened):
                with self.assertRaisesRegex(ValueError, "changed during SHA256"):
                    sha256(source)
            self.assertEqual(sha256(source), hashlib.sha256(b"other").hexdigest())

    def test_exception_closes_the_session(self):
        with self.count_reads() as reads:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with validation_session():
                    sha256(self.source)
                    raise RuntimeError("stop")
            sha256(self.source)
            self.assertEqual(len(reads), 2)

    def test_performance_options_do_not_change_legacy_defaults(self):
        config = dict(room_id="Area_3/office_10", **{
            key: str(self.root / key) for key in
            ("room_cache", "registered_root", "output_root", "torch_hub")})
        original = validate_config(config)
        self.assertNotIn("teacher_batch_size", original)
        self.assertNotIn("aggregation_device", original)
        tuned = validate_config(dict(config, teacher_batch_size=4, aggregation_device="auto"))
        self.assertEqual(tuned["teacher_batch_size"], 4)
        for invalid in (True, 0, -1, 1.5, "4", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_teacher_batch_size(invalid)
        for device in ("cpu", "auto", "cuda", "cuda:1"):
            self.assertEqual(validate_aggregation_device(device), device)
        for invalid in ("cuda:-1", "mps", "", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_aggregation_device(invalid)
        with patch("aligned_data.config.validate_geometry_device") as check:
            self.assertEqual(validate_aggregation_device("auto", check_available=True), "auto")
            check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
