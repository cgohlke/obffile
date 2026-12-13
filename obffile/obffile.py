# obffile.py

# Copyright (c) 2025-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the license text.

r"""Read Imspector object binary format files (OBF and MSR).

Obffile is a Python library to read image and metadata from
Object Binary Format (OBF) and Measurement Summary Record (MSR) image files.
These files are written by Imspector software to store image and metadata
from microscopy experiments.

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD-3-Clause
:Version: 2026.12.12
:DOI: `10.5281/zenodo.18706395 <https://doi.org/10.5281/zenodo.18706395>`_

Quickstart
----------

Install the obffile package and all dependencies from the
`Python Package Index <https://pypi.org/project/obffile/>`_::

    python -m pip install -U obffile[all]

See `Examples`_ and `Documentation <https://www.cgohlke.com/docs/obffile/>`_
for using the programming interface.

Source code and support are available on
`GitHub <https://github.com/cgohlke/obffile>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12.10, 3.13.17, 3.14.11, 3.15.3 64-bit
- `Numpy <https://pypi.org/project/numpy>`_ 2.5.5
- `Xarray <https://pypi.org/project/xarray>`_ 2026.12.0 (recommended)
- `Matplotlib <https://pypi.org/project/matplotlib/>`_ 3.11.2 (optional)
- `Tifffile <https://pypi.org/project/tifffile/>`_ 2026.12.12 (optional)

Revisions
---------

2026.12.12

- Log error on incomplete stack data.
- Update shared code.
- Improve docstrings.

2026.10.20

- Preserve stacks with duplicate names (#1).

2026.10.19

- Return writable stack arrays (memory-mapped views only in 'r+' mode).
- Return zero-copy view of uncompressed, unchunked memory-mapped stacks.
- Read and decompress stack data directly into output array.
- Read flush and chunk position tables in one block.
- Raise ObfFileError on unsupported compression types.
- Raise ObfFileError on cyclic stack links.
- Fix LICENSE file.

2026.6.28

- Add option to memory-map OBF files.
- Support Python 3.15.
- Drop support for Python 3.11 and numpy 2.0 (SPEC0).

2026.2.20

- Initial alpha release.
- …

Notes
-----

This library is in its early stages of development.
Large, backwards-incompatible changes may occur between revisions.

`Imspector <https://imspectordocs.readthedocs.io>`_ is a software platform for
super-resolution and confocal microscopy developed by Abberior Instruments.

The Imspector image file formats (OBF and MSR) are documented at
https://imspectordocs.readthedocs.io/en/latest/fileformat.html.

OBF is a little-endian binary format storing named, multidimensional image
stacks with metadata. Each file has a magic header (``OMAS_BF\n\xff\xff``),
a format version, an XML description, and a linked list of stack records.
Stack data may be uncompressed or zlib-compressed. MSR files embed OBF and
add Imspector-specific data such as window layout and hardware configuration.
The format is designed for forward and backward compatibility.

This library is not feature-complete. Unsupported features currently include
writing or modifying OBF/MSR files, non-OBF based MSR files (for example,
from LaVision BioTec Imspector), reading MSR-specific non-image data
(window positions, hardware configuration), and compression types other
than zlib.

The library has been tested with a limited number of files only.

Other implementations for reading Imspector image files are
`msr-reader <https://github.com/hoerlteam/msr-reader>`_,
`obf_support.py <https://github.com/biosciflo/VISION>`_, and
`bio-formats <https://github.com/ome/bioformats>`_.

Examples
--------

Import functions and classes used in these examples:

>>> from obffile import ObfFile

Read an image stack and metadata from an OBF file:

>>> with ObfFile('tests/data/Test.obf') as obf:
...     assert obf.header.metadata['ome_xml'].startswith('<?xml')
...     for stack in obf.stacks:
...         _ = stack.name, stack.dims, stack.shape, stack.dtype
...     obf.stacks[0].asxarray()
...
<xarray.DataArray 'Abberior STAR RED.Confocal' (T: 18, Z: 2, Y: 339, X: 381)...
array([[[[0, 0, 0, ..., 3, 3, 3],
         [0, 0, 0, ..., 4, 3, 3],
         ...,
         [0, 0, 0, ..., 0, 0, 0],
         [0, 0, 0, ..., 0, 0, 0]]]], shape=(18, 2, 339, 381), dtype=int16)
Coordinates:
    * T        (T) float64 144B 0.0 0.0 0.0 0.0 0.0 0.0 ...
    * Z        (Z) float64 16B 1.25e-07 3.75e-07
    * Y        (Y) float64 3kB 0.0 2e-07 4e-07 ...
    * X        (X) float64 3kB 0.0 2.002e-07 4.003e-07 ...
...

View the image stack and metadata in an OBF file from the console::

    $ python -m obffile tests/data/Test.obf

"""

from __future__ import annotations

__version__ = '2026.12.12'

__all__ = [
    'FILE_EXTENSIONS',
    'ObfFile',
    'ObfFileError',
    'ObfFileHeader',
    'ObfSiUnit',
    'ObfStack',
    'ObfStackFooter',
    'ObfStackHeader',
    'ObfStackSequence',
    '__version__',
    'imread',
]

import contextlib
import dataclasses
import io
import logging
import math
import mmap
import os
import re
import struct
import sys
import threading
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, final, overload, override

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType
    from typing import IO, Any, Literal, Self

    from numpy.typing import DTypeLike, NDArray
    from xarray import DataArray

import numpy


@overload
def imread(
    file: str | os.PathLike[Any] | IO[bytes],
    /,
    stack: int = 0,
    *,
    memmap: bool = False,
    squeeze: bool = True,
    asxarray: Literal[False] = ...,
) -> NDArray[Any]: ...


@overload
def imread(
    file: str | os.PathLike[Any] | IO[bytes],
    /,
    stack: int = 0,
    *,
    memmap: bool = False,
    squeeze: bool = True,
    asxarray: Literal[True] = ...,
) -> DataArray: ...


def imread(
    file: str | os.PathLike[Any] | IO[bytes],
    /,
    stack: int = 0,
    *,
    memmap: bool = False,
    squeeze: bool = True,
    asxarray: bool = False,
) -> NDArray[Any] | DataArray:
    """Return image stack from OBF file as array.

    Dimensions are returned in order stored in file.

    Parameters:
        file:
            Name of Object Binary Format file or seekable binary stream.
        stack:
            Index of image stack to read.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
        squeeze:
            Remove dimensions of length one from stacks.
        asxarray:
            Return image as xarray DataArray instead of NumPy array.

    Returns:
        Image stack data.

    """
    with ObfFile(file, squeeze=squeeze, memmap=memmap) as obf:
        im = obf.stacks[stack]
        return im.asxarray() if asxarray else im.asarray()


class ObfFileError(ValueError):
    """Exception to indicate invalid Object Binary Format file structure."""


class BinaryFile:
    """Binary file.

    :Version: 2026.12.4

    Parameters:
        file:
            File name, seekable binary stream, fsspec OpenFile, or mmap.
        mode:
            File open mode if ``file`` is a file name.
            By default, open file for reading.
            Files are always opened in binary mode.
            Ignored for streams and other file objects.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
            ``mmap.mmap`` objects are always accessed directly.

    Raises:
        TypeError:
            File is a text stream, or an unsupported type.
        ValueError:
            Invalid file name, extension, mode, or stream.
            File stream is not seekable.

    Notes:
        Memory mapping can improve random-access read performance on large
        files or repeated reads of the same file regions by reducing syscall
        overhead and data copying.
        For sequential one-pass reads, regular buffered I/O may be faster.

        File access is not thread-safe unless the file is memory-mapped
        or ``set_lock(True)`` was called.

        This class is shared (inlined) among many modules, for example,
        czifile, liffile, sdtfile, oirfile, obffile, ptufile, and fbdfile.

    """

    _fh: IO[bytes]
    _mm: mmap.mmap | None
    _mv: memoryview | None  # view of _mm
    _path: str  # absolute path of file
    _name: str  # name of file or handle
    _close: bool  # file needs to be closed
    _closed: bool  # file is closed
    _memmap: bool  # open companion files using memmap
    _lock: contextlib.AbstractContextManager[Any]
    _ext: ClassVar[set[str]] = set()  # valid extensions, empty for any

    def __init__(
        self,
        file: str | os.PathLike[str] | IO[bytes] | mmap.mmap,
        /,
        *,
        mode: Literal['r', 'r+'] | None = None,
        memmap: bool = False,
    ) -> None:

        self._mm = None
        self._mv = None
        self._path = ''
        self._name = 'Unnamed'
        self._close = False
        self._closed = False
        self._memmap = bool(memmap)
        self._lock = contextlib.nullcontext()

        if isinstance(file, str | os.PathLike):
            ext = os.path.splitext(file)[-1].lower()
            if self._ext and ext not in self._ext:
                msg = f'invalid file extension: {ext!r} not in {self._ext!r}'
                raise ValueError(msg)
            if mode is None:
                mode = 'r'
            else:
                if mode[-1:] == 'b':
                    # accept 'rb'/'r+b'
                    mode = mode[:-1]  # type: ignore[assignment]
                if mode not in {'r', 'r+'}:
                    msg = f'invalid {mode=!r}'
                    raise ValueError(msg)
            self._path = os.path.abspath(file)
            self._close = True
            self._fh = open(self._path, mode + 'b')  # noqa: SIM115

        elif hasattr(file, 'seek'):
            # binary stream: open file, BytesIO, fsspec LocalFileOpener
            if isinstance(file, io.TextIOBase):  # type: ignore[unreachable]
                msg = (  # type: ignore[unreachable]
                    f'{file=!r} is not open in binary mode'
                )
                raise TypeError(msg)

            self._fh = file  # type: ignore[assignment]
            if not self._is_seekable(self._fh):
                msg = f'{file=!r} is not seekable'
                raise ValueError(msg)
            self._path = self._file_path(file)

        elif hasattr(file, 'open'):
            # fsspec OpenFile
            self._fh = file.open()
            self._close = True
            fh: object = self._fh
            if isinstance(fh, io.TextIOBase):
                with contextlib.suppress(Exception):
                    fh.close()
                msg = f'{file=!r} is not open in binary mode'
                raise TypeError(msg)
            if not self._is_seekable(self._fh):
                with contextlib.suppress(Exception):
                    self._fh.close()
                msg = f'{file=!r} is not seekable'
                raise ValueError(msg)
            self._path = self._file_path(file)

        else:
            msg = f'cannot handle {type(file)=}'
            raise TypeError(msg)

        name = getattr(file, 'name', None)
        if isinstance(name, str | os.PathLike) and os.fspath(name):
            self._name = os.path.basename(name)
        elif self._path:
            self._name = os.path.basename(self._path)
        else:
            self._name = type(file).__name__

        _fh: Any = self._fh
        if isinstance(_fh, mmap.mmap):
            # mmap objects lack readinto and writable
            self._mm = _fh
            self._mv = memoryview(self._mm)
        elif memmap:
            try:
                access = (
                    mmap.ACCESS_WRITE
                    if self._fh.writable()
                    else mmap.ACCESS_READ
                )
                self._mm = mmap.mmap(self._fh.fileno(), 0, access=access)
                self._mv = memoryview(self._mm)
            except (OSError, ValueError, AttributeError):
                # empty file or stream without file descriptor
                pass

    @staticmethod
    def _is_seekable(fh: Any, /) -> bool:
        """Return whether file handle supports random access."""
        try:
            fh.tell()
            # e.g. fsspec HTTPStreamFile for servers without range requests
            seekable = getattr(fh, 'seekable', None)
            return seekable is None or bool(seekable())
        except Exception:
            return False

    @staticmethod
    def _file_path(file: Any, /) -> str:
        """Return path of file object, absolute if on local file system."""
        path = getattr(file, 'path', None)
        if isinstance(path, str) and path:
            protocol = getattr(getattr(file, 'fs', None), 'protocol', 'file')
            if isinstance(protocol, str):
                protocol = (protocol,)
            if 'file' in protocol or 'local' in protocol:
                return os.path.abspath(path)
            return path
        name = getattr(file, 'name', None)
        if isinstance(name, str | os.PathLike) and os.fspath(name):
            return os.path.abspath(name)
        return ''

    @property
    def filehandle(self) -> IO[bytes]:
        """File handle."""
        return self._fh

    @property
    def filepath(self) -> str:
        """Absolute path to file, or empty string if no path is available."""
        return self._path

    @property
    def filename(self) -> str:
        """Basename of file path, or empty string if no path is available."""
        return os.path.basename(self._path)

    @property
    def dirname(self) -> str:
        """Directory of file, or empty string if no path is available."""
        return os.path.dirname(self._path)

    @property
    def name(self) -> str:
        """Display name of file."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        self._name = value

    @property
    def attrs(self) -> dict[str, Any]:
        """Selected metadata."""
        return {'name': self.name, 'filepath': self.filepath}

    @property
    def lock(self) -> contextlib.AbstractContextManager[Any]:
        """Lock for thread-safe file access."""
        return self._lock

    def set_lock(self, enabled: bool, /) -> None:  # noqa: FBT001
        """Enable or disable thread-safe file access.

        Parameters:
            enabled:
                If ``True``, use ``threading.RLock``, else use no-op lock.
                Has no effect when memory-mapped I/O is active.
                Do not call while other threads access the file.

        """
        if self._mm is not None:
            return
        self._lock = threading.RLock() if enabled else contextlib.nullcontext()

    def _write_at(
        self, offset: int, data: bytes | bytearray | memoryview, /
    ) -> None:
        """Write bytes to file at given offset.

        Parameters:
            offset:
                Byte offset from start of file.
            data:
                Data to write.

        """
        mv = self._mv
        if mv is not None and not mv.readonly:
            # slicing would silently write at negative or clipped offsets
            end = offset + len(data)
            if offset < 0 or end > len(mv):
                msg = (
                    f'cannot write {len(data)} bytes at {offset=} past end '
                    f'of memory-mapped file of size {len(mv)}'
                )
                raise ValueError(msg)
            mv[offset:end] = data
        else:
            # regular streams reject negative offsets
            with self._lock:
                self._fh.seek(offset)
                self._fh.write(data)
            self.__dict__.pop('filesize', None)

    def _read_at(self, offset: int, size: int, /) -> bytes | memoryview:
        """Read bytes from file at given offset.

        For memory-mapped files, returned bytes are exposed as a
        ``memoryview`` of the mapping. Keeping that view alive may keep
        the memory map (and associated file resources/lock) alive.

        Parameters:
            offset:
                Byte offset from start of file.
            size:
                Number of bytes to read. If ``-1``, read to end of file.

        """
        # hot path for small reads; regular streams reject bad arguments
        mv = self._mv
        if mv is not None:
            if offset < 0 or size < 0:
                # slicing would silently misread; size=-1 reads to end
                if offset < 0 or size < -1:
                    msg = f'{offset=} < 0 or {size=} < -1'
                    raise ValueError(msg)
                return mv[offset:]
            return mv[offset : offset + size]
        # do not allocate more than available for corrupted sizes
        # size = min(size, max(0, self.filesize - offset))
        fh = self._fh
        with self._lock:
            fh.seek(offset)
            return fh.read(size)

    def _read_into(self, offset: int, buffer: NDArray[numpy.uint8], /) -> int:
        """Read bytes from file at given offset into existing buffer.

        Parameters:
            offset:
                Byte offset from start of file.
            buffer:
                Flat, writable NumPy array.

        Returns:
            Number of bytes read.

        """
        # hot path for bulk reads shared by many modules: keep it minimal.
        # Buffered streams fill the buffer in one readinto call until EOF;
        # do not add short-read loops or typed-buffer handling here.
        nbytes = len(buffer)
        mv = self._mv
        if mv is not None:
            if offset < 0:
                # slicing would silently index from the end of the map
                msg = f'{offset=} < 0'
                raise ValueError(msg)
            n = min(nbytes, max(0, len(mv) - offset))
            buffer[:n] = numpy.frombuffer(mv[offset : offset + n], numpy.uint8)
            return n

        fh = self._fh
        with self._lock:
            fh.seek(offset)
            try:
                return fh.readinto(buffer)  # type: ignore[attr-defined, no-any-return]
            except (AttributeError, io.UnsupportedOperation):
                # stream without readinto; do not swallow real I/O errors
                data = fh.read(nbytes)
                buffer[: len(data)] = numpy.frombuffer(data, numpy.uint8)
                return len(data)

    def _read_array(
        self,
        offset: int,
        count: int,
        dtype: DTypeLike,
        *,
        copy: bool = False,
        writable: bool = False,
        truncate: bool | None = False,
    ) -> NDArray[Any]:
        """Read NumPy array from file at given offset.

        For memory-mapped files, returned data are exposed directly as a
        NumPy array view of the mapping (zero copy).
        Keeping that array alive may keep the memory map (and associated file
        resources/lock) alive.

        Parameters:
            offset:
                Byte offset from start of file.
            count:
                Number of elements to read. If ``-1``, read to end of file.
            dtype:
                Array element type.
            copy:
                Always return detached copy in main memory.
                For memory-mapped files, bypass the direct-view fast path.
            writable:
                By default, return read-only array from memory-mapped file.
                Prevents accidental modification of underlying writable file.
                Arrays from read-only memory maps are always read-only.
                Has no effect for non-memory-mapped files (always writable).
            truncate:
                Allow partial reads of array.
                If ``None``, log error on partial read.
                If ``False``, raise ValueError on partial read.

        """
        dtype = numpy.dtype(dtype)
        itemsize = dtype.itemsize

        mv = self._mv
        if mv is not None:
            if offset < 0 or count < -1:
                # slicing would silently misread, regular streams raise
                msg = f'{offset=} < 0 or {count=} < -1'
                raise ValueError(msg)
            if count == -1:
                count = max(0, (len(mv) - offset) // itemsize)
            nbytes = count * itemsize
            size = min(nbytes, max(0, len(mv) - offset))
            n = size - size % itemsize
            if copy:
                # ndarray.copy is slow for structured dtypes
                array = numpy.frombuffer(
                    bytearray(mv[offset : offset + n]), dtype
                )
            else:
                array = numpy.frombuffer(mv[offset : offset + n], dtype)
                if not writable and array.flags.writeable:
                    array.flags.writeable = False
        elif count > -1:
            # read directly, routing through _read_into adds per-call overhead
            fh = self._fh
            nbytes = count * itemsize
            # do not allocate more than available for corrupted sizes
            # available = max(0, (self.filesize - offset) // itemsize)
            # array = numpy.empty(min(count, available), dtype)
            array = numpy.empty(count, dtype)
            with self._lock:
                fh.seek(offset)
                # array.data builds slow temporary format for structured dtypes
                n = fh.readinto(array)  # type: ignore[attr-defined]
        else:
            if count < -1:
                msg = f'{count=} < -1'
                raise ValueError(msg)
            fh = self._fh
            with self._lock:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                count = max(0, (size - offset) // itemsize)
                nbytes = count * itemsize
                array = numpy.empty(count, dtype)
                fh.seek(offset)
                n = fh.readinto(array)  # type: ignore[attr-defined]

        if n != nbytes:
            array = array[: n // itemsize]
            msg = f'expected {count} items, got {n // itemsize}'
            if truncate is None:
                logging.getLogger(__name__.split('.', 1)[0]).error(msg)
            elif not truncate:
                raise ValueError(msg)

        return array

    @cached_property
    def filesize(self) -> int:
        """Size of file in bytes."""
        if self._mm is not None:
            return len(self._mm)
        fh = self._fh
        if not fh.writable():
            # fstat does not see unflushed writes
            try:
                return os.fstat(fh.fileno()).st_size
            except (AttributeError, io.UnsupportedOperation, OSError):
                pass
        with self._lock:
            pos = fh.tell()
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(pos)
        return size

    @property
    def writable(self) -> bool:
        """File is open for writing."""
        if self._mv is not None:
            return not self._mv.readonly
        return self._fh.writable()

    @property
    def memmapped(self) -> bool:
        """File is memory-mapped."""
        return self._mm is not None

    @property
    def closed(self) -> bool:
        """File is closed."""
        return self._closed

    def close(self) -> None:
        """Close file."""
        self._closed = True  # always report file as closed
        self._mv = None  # do not release(), threads may hold local refs
        if self._mm is not None and self._mm is not self._fh:  # type: ignore[comparison-overlap]
            with contextlib.suppress(Exception):
                self._mm.close()
        if self._close:
            with contextlib.suppress(Exception):
                self._fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @override
    def __repr__(self) -> str:
        return f'<{self.__class__.__name__} {self._name!r}>'


@final
class ObfFile(BinaryFile):
    """Object Binary Format file.

    ObfFile instances are not thread-safe. Attributes are read-only unless
    the corresponding property defines a setter.

    ObfFile instances must be closed with :py:meth:`ObfFile.close`,
    which is automatically called when using the ``with`` statement.

    Parameters:
        file:
            Name of Object Binary Format file or seekable binary stream.
        mode:
            File open mode if ``file`` is a file name.
            By default, open file for reading.
            Files are always opened in binary mode.
            Ignored for streams and other file objects.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
        squeeze:
            Remove dimensions of length one from stacks.

    Raises:
        ObfFileError:
            File is not an OBF file or is corrupted.

    """

    header: ObfFileHeader
    """Parsed OBF file header."""

    _squeeze: bool  # remove dimensions of length one from stacks

    def __init__(
        self,
        file: str | os.PathLike[Any] | IO[bytes],
        /,
        *,
        memmap: bool = False,
        squeeze: bool = True,
        mode: Literal['r', 'r+'] | None = None,
    ) -> None:
        super().__init__(file, mode=mode, memmap=memmap)

        self._squeeze = bool(squeeze)
        try:
            self.header = ObfFileHeader.fromfile(self._fh)
        except ObfFileError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            msg = 'invalid Imspector image file'
            raise ObfFileError(msg) from exc

    @cached_property
    def stacks(self) -> ObfStackSequence:
        """Sequence of image stacks in file."""
        return ObfStackSequence(self)

    @override
    def __enter__(self) -> Self:
        return self

    @override
    def __str__(self) -> str:
        return indent(
            repr(self),
            f'path: {self._path}',
            self.header,
            self.stacks,
        )


class ObfStack:
    """Image stack inside OBF file."""

    header: ObfStackHeader
    """Parsed stack header."""

    footer: ObfStackFooter
    """Parsed stack footer."""

    _parent: ObfFile
    _dtype: numpy.dtype[Any]

    def __init__(self, parent: ObfFile, /) -> None:
        self._parent = parent
        self.header = ObfStackHeader.fromfile(self._parent._fh)
        self.footer = ObfStackFooter.fromfile(self._parent._fh, self.header)

        # parse dtype and samples-per-pixel from header flags
        dtype_flags = self.header.data_type
        is_complex = bool(dtype_flags & 0x40000000)
        if is_complex:
            dtype_flags ^= 0x40000000

        self._spp = {
            0x00000400: 3,  # RGB
            0x00000800: 4,  # RGBA
        }.get(dtype_flags, 1)

        dtype = {
            0x00000001: numpy.uint8,
            0x00000002: numpy.int8,
            0x00000004: numpy.uint16,
            0x00000008: numpy.int16,
            0x00000010: numpy.uint32,
            0x00000020: numpy.int32,
            0x00000040: numpy.float32,
            0x00000080: numpy.float64,
            0x00000400: numpy.uint8,  # RGB
            0x00000800: numpy.uint8,  # RGBA
            0x00001000: numpy.uint64,
            0x00002000: numpy.int64,
            0x00010000: numpy.bool_,
        }.get(dtype_flags)
        if dtype is None:
            msg = f'unknown OMAS_DT flags {dtype_flags:#010x}'
            raise ObfFileError(msg)
        if is_complex:
            if dtype == numpy.float32:
                dtype = numpy.complex64
            elif dtype == numpy.float64:
                dtype = numpy.complex128
            else:
                msg = 'complex flag is only valid for float32 and float64'
                raise ObfFileError(msg)
        self._dtype = numpy.dtype(dtype)

    @property
    def name(self) -> str:
        """Stack name."""
        return self.header.name

    @property
    def dtype(self) -> numpy.dtype[Any]:
        """Data type of image stack."""
        return self._dtype

    @cached_property
    def sizes(self) -> dict[str, int]:
        """Ordered mapping of dimension name to length."""
        # empty footer labels default to a letter from 'XYZCT' or the index
        # TODO: get dimension order from OME metadata DimensionOrder?
        hdr = self.header
        raw_shape = list(hdr.res)  # len == rank, stored as [d0, d1, ..., dN]
        raw_labels = list(self.footer.labels)
        if len(raw_labels) < len(raw_shape):
            raw_labels += [
                str(i) for i in range(len(raw_labels), len(raw_shape))
            ]
        # OBF stores dimension 0 first (X is fastest on disk)
        shape_rev = raw_shape[::-1]
        labels_rev = raw_labels[::-1]
        orig_idx_rev = list(range(hdr.rank - 1, -1, -1))
        seen: set[str] = set()
        result: dict[str, int] = {}
        for orig_i, size, lbl in zip(
            orig_idx_rev, shape_rev, labels_rev, strict=True
        ):
            if self._parent._squeeze and size == 1:
                continue
            key = lbl.strip()
            if not key:
                key = 'XYZCT'[orig_i] if orig_i < 5 else str(orig_i)
            base = key
            n = 2
            while key in seen:
                key = f'{base}{n}'
                n += 1
            seen.add(key)
            result[key] = size
        if self._spp > 1:
            result['S'] = self._spp
        return result

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of image stack."""
        return tuple(self.sizes.values())

    @property
    def dims(self) -> tuple[str, ...]:
        """Dimension names of image stack."""
        return tuple(self.sizes.keys())

    @property
    def ndim(self) -> int:
        """Number of image stack dimensions."""
        return len(self.sizes)

    @property
    def nbytes(self) -> int:
        """Number of bytes consumed by image stack."""
        size = 1
        for i in self.sizes.values():
            size *= i
        return size * self.dtype.itemsize

    @property
    def size(self) -> int:
        """Number of elements in image stack."""
        size = 1
        for i in self.sizes.values():
            size *= i
        return size

    @cached_property
    def coords(self) -> dict[str, NDArray[Any]]:
        """Mapping of dimension names to physical coordinate arrays."""
        hdr = self.header
        dim_keys = [k for k in self.sizes if k != 'S']
        raw_shape = list(hdr.res)
        orig_idx_rev = range(hdr.rank - 1, -1, -1)
        orig_indices = [
            orig_i
            for orig_i, size in zip(orig_idx_rev, raw_shape[::-1], strict=True)
            if not (self._parent._squeeze and size == 1)
        ]
        # TODO: use footer si_dimension and si_dimensions?
        result: dict[str, NDArray[Any]] = {}
        for orig_i, key in zip(orig_indices, dim_keys, strict=True):
            size = hdr.res[orig_i]
            if orig_i in self.footer.col_positions:
                result[key] = numpy.asarray(self.footer.col_positions[orig_i])
            elif size > 0:
                length = (
                    hdr.lengths[orig_i] if orig_i < len(hdr.lengths) else 0.0
                )
                offset = (
                    hdr.offsets[orig_i] if orig_i < len(hdr.offsets) else 0.0
                )
                result[key] = numpy.linspace(
                    offset, offset + length, size, endpoint=False
                )
        return result

    @cached_property
    def attrs(self) -> dict[str, Any]:
        """Selected metadata."""
        attrs: dict[str, Any] = {
            'description': self.header.description,
        }
        if self.footer.si_value is not None:
            attrs['si_value'] = str(self.footer.si_value)
        if self.footer.si_dimensions:
            hdr = self.header
            si_dims = self.footer.si_dimensions[: hdr.rank][::-1]
            attrs['si_dimensions'] = tuple(
                str(s)
                for s, size in zip(si_dims, list(hdr.res)[::-1], strict=True)
                if not (self._parent._squeeze and size == 1)
            )
        if self.footer.col_labels:
            attrs['col_labels'] = {
                axis: tuple(labels)
                for axis, labels in self.footer.col_labels.items()
            }
        if self.footer.metadata:
            attrs['metadata'] = self.footer.metadata
        if self.footer.tag_dictionary:
            attrs['tag_dictionary'] = self.footer.tag_dictionary
        return attrs

    def asarray(self) -> NDArray[Any]:
        """Return stack data as NumPy array."""
        hdr = self.header
        ftr = self.footer

        num_chunks = ftr.num_chunk_positions or 0

        if hdr.compression_type not in {0, 1}:
            msg = f'unsupported compression type {hdr.compression_type}'
            raise ObfFileError(msg)

        parent = self._parent
        itemsize = self._dtype.itemsize
        nbytes = self.size * itemsize
        incomplete = (
            ftr.samples_written is not None
            and 0 < ftr.samples_written < self.size
        )
        if incomplete:
            logger().error(
                (
                    'stack %r is incomplete: '
                    'footer reports %d of %d samples written'
                ),
                self.name,
                ftr.samples_written,
                self.size,
            )

        fragments: list[tuple[int, int]]
        if num_chunks == 0:
            fragments = [(hdr.data_pos, hdr.data_length)]
            mv = parent._mv
            if hdr.compression_type == 0 and mv is not None:
                n = min(hdr.data_length, max(0, len(mv) - hdr.data_pos))
                if n >= nbytes:
                    # zero-copy view of memory-mapped file.
                    # writable if file was opened with 'r+'
                    return numpy.frombuffer(
                        mv[hdr.data_pos : hdr.data_pos + nbytes],
                        dtype=self._dtype,
                    ).reshape(self.shape)
        else:
            # chunked / interleaved read (format version 6)
            #
            # chunk_positions[i] = (lo, fo) where:
            #   lo = cumulative compressed bytes read BEFORE seeking
            #   fo = file offset relative to data_pos to seek to
            #
            # The data is stored in non-contiguous file fragments.
            # The algorithm splices the fragments into one byte string
            # which is then decompressed once.
            end_disk = ftr.stack_end_used_disk or (
                hdr.data_pos + hdr.data_length
            )
            last_lo, last_fo = ftr.chunk_positions[-1]

            # total compressed bytes: bytes before last fragment + bytes in
            # last fragment up to stack_end_used_disk
            bytes_written = last_lo + (end_disk - hdr.data_pos - last_fo)

            pos = 0
            idx = 0
            read_pos = hdr.data_pos
            fragments = []
            while pos < bytes_written:
                n = bytes_written - pos
                next_read_pos = read_pos + n
                if idx < len(ftr.chunk_positions):
                    lo, fo = ftr.chunk_positions[idx]
                    if pos + n > lo:
                        n = lo - pos
                        next_read_pos = fo + hdr.data_pos
                        idx += 1
                if n > 0:
                    fragments.append((read_pos, n))
                pos += n
                read_pos = next_read_pos

        # read or decompress fragments directly into final buffer
        buffer = numpy.empty(nbytes, dtype=numpy.uint8)
        pos = 0
        if hdr.compression_type == 0:
            for offset, size in fragments:
                size = min(size, nbytes - pos)  # noqa: PLW2901
                if size <= 0:
                    break
                n = parent._read_into(offset, buffer[pos : pos + size])
                pos += n
                if n < size:
                    break
        else:
            decomp = zlib.decompressobj()
            for offset, size in fragments:
                data: bytes | memoryview = parent._read_at(offset, size)
                while data and pos < nbytes and not decomp.eof:
                    # bound size of temporary decompressed blocks
                    out = decomp.decompress(data, min(nbytes - pos, 16777216))
                    buffer[pos : pos + len(out)] = numpy.frombuffer(
                        out, dtype=numpy.uint8
                    )
                    pos += len(out)
                    data = decomp.unconsumed_tail
                if pos >= nbytes or decomp.eof:
                    break

        # zero trailing partial element and missing (partially written) data
        pos -= pos % itemsize
        if pos < nbytes and not incomplete:
            logger().error(
                'stack %r is incomplete: read %d of %d samples; '
                'zero-filling the remainder',
                self.name,
                pos // itemsize,
                self.size,
            )
        buffer[pos:] = 0

        return buffer.view(self._dtype).reshape(self.shape)

    def asxarray(self) -> DataArray:
        """Return stack data and selected metadata as xarray DataArray."""
        from xarray import DataArray

        return DataArray(
            self.asarray(),
            coords=self.coords,
            dims=self.dims,
            name=self.name,
            attrs=self.attrs,
        )

    @override
    def __str__(self) -> str:
        return indent(
            repr(self)[1:-1],
            self.header,
            self.footer,
        )

    @override
    def __repr__(self) -> str:
        dims = ', '.join(f'{k}: {v}' for k, v in self.sizes.items())
        return f'<ObfStack {self.name!r} ({dims}) {self._dtype}>'


@final
class ObfStackSequence(Sequence[ObfStack]):
    """Sequence of stacks in OBF file."""

    __slots__ = ('_parent', '_stacks')

    _parent: ObfFile
    _stacks: list[ObfStack]

    def __init__(self, parent: ObfFile, /) -> None:
        self._parent = parent
        self._stacks = []

        visited: set[int] = set()
        next_pos = parent.header.first_stack_pos
        while next_pos != 0:
            if next_pos in visited:
                msg = f'cyclic stack link at {next_pos}'
                raise ObfFileError(msg)
            visited.add(next_pos)
            parent._fh.seek(next_pos)
            stack = ObfStack(parent)
            # stack names are not unique; for example, they may be empty
            self._stacks.append(stack)
            next_pos = stack.header.next_stack_pos

    def find(
        self,
        key: str,
        /,
        *,
        flags: int = re.IGNORECASE,
        default: Any = None,
    ) -> ObfStack | None:
        """Return first stack with name matching pattern, if any.

        Parameters:
            key:
                Regular expression pattern to match stack name.
            flags:
                Regular expression flags.
            default:
                Value to return if no stack with matching name found.

        """
        pattern = re.compile(key, flags=flags)
        for stack in self._stacks:
            value = stack.name
            if pattern.search(value) is not None:
                return stack
        return default  # type: ignore[no-any-return]

    def findall(
        self,
        key: str,
        /,
        *,
        flags: int = re.IGNORECASE,
    ) -> tuple[ObfStack, ...]:
        """Return all stacks with name matching pattern.

        Parameters:
            key:
                Regular expression pattern to match stack name.
            flags:
                Regular expression flags.

        """
        pattern = re.compile(key, flags=flags)
        images = []
        for stack in self._stacks:
            value = stack.name
            if pattern.search(value) is not None:
                images.append(stack)
        return tuple(images)

    @override
    def __getitem__(  # type: ignore[override]
        self,
        key: int | str,
        /,
    ) -> ObfStack:
        """Return stack at index or first stack with name matching pattern.

        Raises:
            IndexError:
                Integer index is out of range.
            KeyError:
                No stack with matching name pattern was found.

        """
        if isinstance(key, int | numpy.integer):
            index = int(key)
            try:
                return self._stacks[index]
            except IndexError:
                msg = f'stack {index=} out of range'
                raise IndexError(msg) from None
        for stack in self._stacks:
            if stack.name == key:
                return stack
        pattern = re.compile(key, flags=re.IGNORECASE)
        for stack in self._stacks:
            if pattern.search(stack.name) is not None:
                return stack
        msg = f'stack {key!r} not found'
        raise KeyError(msg)

    @override
    def __len__(self) -> int:
        return len(self._stacks)

    @override
    def __iter__(self) -> Iterator[ObfStack]:
        return iter(self._stacks)

    @override
    def __repr__(self) -> str:
        return f'<{self.__class__.__name__} len={len(self._stacks)}>'

    @override
    def __str__(self) -> str:
        return indent(repr(self)[1:-1], *self._stacks)


@dataclass(slots=True, frozen=True)
class ObfFileHeader:
    """OBF file header (``OMAS_BF``)."""

    _FMT: ClassVar[struct.Struct] = struct.Struct('<10sIQI')

    format_version: int
    """File format version."""

    description: str
    """File-level XML description string."""

    first_stack_pos: int
    """File offset of first stack header."""

    meta_data_position: int | None
    """File offset of file-level tag dictionary, if any."""

    metadata: dict[str, str]
    """File-level tag dictionary (for example, ``'ome_xml'``)."""

    @override
    def __str__(self) -> str:
        return dataclass_str(self)

    @classmethod
    def fromfile(cls, fh: IO[bytes]) -> Self:
        """Read and validate OBF file header from open file."""
        start = fh.tell()
        raw = fh.read(cls._FMT.size)
        if raw[:10] != b'OMAS_BF\n\xff\xff':
            fh.seek(start)
            head = fh.read(64)
            if b'CDataStack' in head or b'CProperty' in head:
                msg = 'LaVision BioTec Imspector MSR files are not supported'
                raise ObfFileError(msg)
            msg = f'invalid file magic: {raw[:10]!r}'
            raise ObfFileError(msg)
        _, fmt_ver, first_stack_pos, descr_len = cls._FMT.unpack(raw)
        description = read_strn(fh, descr_len)
        meta_data_position: int | None = None
        metadata: dict[str, str] = {}
        if fmt_ver >= 2:
            meta_data_position = int(struct.unpack('<Q', fh.read(8))[0])
            pos_restore = fh.tell()
            fh.seek(meta_data_position)
            metadata = read_tag_dict(fh)
            fh.seek(pos_restore)
        return cls(
            format_version=int(fmt_ver),
            description=description,
            first_stack_pos=int(first_stack_pos),
            meta_data_position=meta_data_position,
            metadata=metadata,
        )


@dataclass(slots=True, frozen=True)
class ObfStackHeader:
    """OBF stack header (``OMAS_BF_STACK``)."""

    _FMT: ClassVar[struct.Struct] = struct.Struct('<16s17I30d5I3Q')

    format_version: int
    """Stack format version."""

    rank: int
    """Number of active dimensions."""

    res: tuple[int, ...]
    """Number of pixels along each dimension (first ``rank`` values)."""

    lengths: tuple[float, ...]
    """Physical length along each dimension in metres."""

    offsets: tuple[float, ...]
    """Physical offset along each dimension in metres."""

    data_type: int
    """OMAS_DT flags encoding element type."""

    compression_type: int
    """0 = uncompressed, 1 = zlib."""

    compression_level: int
    """Zlib compression level."""

    name: str
    """Stack name."""

    description: str
    """Stack XML description string."""

    data_pos: int
    """File offset of first data byte."""

    data_length: int
    """Number of data bytes on disk."""

    next_stack_pos: int
    """File offset of next stack header, or 0 if last stack."""

    @override
    def __str__(self) -> str:
        return dataclass_str(self)

    @classmethod
    def fromfile(cls, fh: IO[bytes]) -> Self:
        """Read OBF stack header from open file."""
        position = fh.tell()
        vals = cls._FMT.unpack(fh.read(cls._FMT.size))
        magic = vals[0]
        if magic != b'OMAS_BF_STACK\n\xff\xff':
            msg = f'invalid stack magic at offset {position}: {magic!r}'
            raise ObfFileError(msg)
        fmt_ver = int(vals[1])
        rank = int(vals[2])
        res = tuple(int(v) for v in vals[3:18])
        lengths = tuple(float(v) for v in vals[18:33])
        offsets = tuple(float(v) for v in vals[33:48])
        data_type = int(vals[48])
        compression_type = int(vals[49])
        compression_level = int(vals[50])
        name_len = int(vals[51])
        descr_len = int(vals[52])
        # vals[53] = reserved (uint64)
        data_length = int(vals[54])
        next_stack_pos = int(vals[55])
        name = read_strn(fh, name_len)
        description = read_strn(fh, descr_len)
        data_pos = fh.tell()
        return cls(
            format_version=fmt_ver,
            rank=rank,
            res=res[:rank],
            lengths=lengths[:rank],
            offsets=offsets[:rank],
            data_type=data_type,
            compression_type=compression_type,
            compression_level=compression_level,
            name=name,
            description=description,
            data_pos=data_pos,
            data_length=data_length,
            next_stack_pos=next_stack_pos,
        )


@dataclass(slots=True, frozen=False)
class ObfStackFooter:
    """OBF stack footer (version-incremental)."""

    # V1
    size: int = 0
    """Total size of fixed footer region in bytes."""

    has_col_positions: tuple[int, ...] = field(default_factory=tuple)
    """Per-axis flag: non-zero if physical column positions are stored."""

    has_col_labels: tuple[int, ...] = field(default_factory=tuple)
    """Per-axis flag: non-zero if column label strings are stored."""

    metadata_length: int = 0
    """Length in bytes of legacy metadata string."""

    # V2
    si_value: ObfSiUnit | None = None
    """SI unit of pixel (sample) values."""

    si_dimensions: list[ObfSiUnit] = field(default_factory=list)
    """SI units of coordinate axes."""

    # V3
    num_flush_points: int = 0
    """Number of zlib flush points."""

    flush_block_size: int | None = None
    """Block size between flush points."""

    # V4
    tag_dictionary_length: int | None = None
    """Byte length of stack-level tag dictionary."""

    # V5
    stack_end_disk: int | None = None
    """File offset past end of complete stack."""

    min_format_version: int | None = None
    """Minimum format version required to read this stack."""

    # V5a
    stack_end_used_disk: int | None = None
    """File offset past actually written data."""

    # V6
    samples_written: int | None = None
    """Number of samples actually written (0 = all expected)."""

    num_chunk_positions: int | None = None
    """Number of interleaved-chunk position entries."""

    # post-footer variable-length data
    labels: list[str] = field(default_factory=list)
    """Axis label strings for each dimension."""

    col_positions: dict[int, tuple[float, ...]] = field(default_factory=dict)
    """Physical position arrays keyed by axis index."""

    col_labels: dict[int, list[str]] = field(default_factory=dict)
    """Column label strings keyed by axis index."""

    metadata: str = ''
    """Legacy metadata string."""

    flush_positions: list[int] = field(default_factory=list)
    """File offsets of zlib flush points."""

    tag_dictionary: dict[str, str] = field(default_factory=dict)
    """Stack-level tag dictionary."""

    chunk_positions: list[tuple[int, int]] = field(default_factory=list)
    """Interleaved-chunk entries as ``(logical_offset, file_offset)`` pairs."""

    @override
    def __str__(self) -> str:
        return dataclass_str(self)

    @classmethod
    def fromfile(cls, fh: IO[bytes], header: ObfStackHeader) -> Self:
        """Read OBF stack footer from open file."""
        fmt_ver = header.format_version
        rank = header.rank
        footer_pos = header.data_pos + header.data_length
        self = cls()

        if fmt_ver >= 1:
            fh.seek(footer_pos)
            # V1 fixed block:
            # size(1) + has_col_positions(15) + has_col_labels(15)
            #   + metadata_length(1) = 32 uint32s
            v1 = struct.unpack('<32I', fh.read(128))
            self.size = int(v1[0])
            self.has_col_positions = tuple(int(x) for x in v1[1:16])[:rank]
            self.has_col_labels = tuple(int(x) for x in v1[16:31])[:rank]
            self.metadata_length = int(v1[31])

            if fmt_ver >= 2:
                # V2: si_value + si_dimensions[15], each <18id> (80 bytes)
                self.si_value = ObfSiUnit.fromfile(fh)
                # OMAS_BF_MAX_DIMENSIONS = 15
                self.si_dimensions = [
                    ObfSiUnit.fromfile(fh) for _ in range(15)
                ]

            if fmt_ver >= 3:
                # V3: num_flush_points, flush_block_size
                self.num_flush_points, self.flush_block_size = struct.unpack(
                    '<2Q', fh.read(16)
                )

            if fmt_ver >= 4:
                # V4: tag_dictionary_length
                self.tag_dictionary_length = struct.unpack('<Q', fh.read(8))[0]

            if fmt_ver >= 5:
                # V5: stack_end_disk (uint64) + min_format_version (uint32)
                self.stack_end_disk, self.min_format_version = struct.unpack(
                    '<QI', fh.read(12)
                )

            if fmt_ver >= 6:
                # V5a: stack_end_used_disk
                self.stack_end_used_disk = struct.unpack('<Q', fh.read(8))[0]
                # V6: samples_written, num_chunk_positions
                self.samples_written, self.num_chunk_positions = struct.unpack(
                    '<2Q', fh.read(16)
                )

            # seek past fixed footer region (skip unknown future fields)
            fh.seek(footer_pos + self.size)

            # post-footer variable-length data:

            # 1. axis labels (rank x length-prefixed string)
            self.labels = [read_strn(fh) for _ in range(rank)]

            # 2. column positions (doubles) for flagged axes
            for i, has_pos in enumerate(self.has_col_positions):
                if has_pos:
                    n = header.res[i]
                    self.col_positions[i] = struct.unpack(
                        f'<{n}d', fh.read(n * 8)
                    )

            # 3. column labels (strings) for flagged axes
            for i, has_lbl in enumerate(self.has_col_labels):
                if has_lbl:
                    n = header.res[i]
                    self.col_labels[i] = [read_strn(fh) for _ in range(n)]

            # 4. legacy metadata string
            if self.metadata_length > 0:
                self.metadata = read_strn(fh, self.metadata_length)

            # 5. flush positions
            if self.num_flush_points:
                size = int(self.num_flush_points) * 8
                data = fh.read(size)
                if len(data) != size:
                    msg = 'truncated flush positions'
                    raise ObfFileError(msg)
                self.flush_positions = [
                    v for (v,) in struct.iter_unpack('<Q', data)
                ]

            # 6. tag dictionary
            if self.tag_dictionary_length:
                buf = io.BytesIO(fh.read(int(self.tag_dictionary_length)))
                self.tag_dictionary = read_tag_dict(buf)

            # 7. chunk positions: (logical_offset, file_offset) pairs
            num_chunks = self.num_chunk_positions or 0
            if num_chunks:
                size = int(num_chunks) * 16
                data = fh.read(size)
                if len(data) != size:
                    msg = 'truncated chunk positions'
                    raise ObfFileError(msg)
                self.chunk_positions = list(struct.iter_unpack('<2Q', data))

        return self


@dataclass(slots=True, frozen=True)
class ObfSiUnit:
    """SI unit stored as rational exponents and scale factor.

    Each base-unit field is a ``(numerator, denominator)`` int32 pair.
    """

    _FMT: ClassVar[struct.Struct] = struct.Struct('<18id')

    meters: tuple[int, int]
    kilograms: tuple[int, int]
    seconds: tuple[int, int]
    amperes: tuple[int, int]
    kelvin: tuple[int, int]
    moles: tuple[int, int]
    candela: tuple[int, int]
    radian: tuple[int, int]
    steradian: tuple[int, int]
    scale_factor: float

    @override
    def __str__(self) -> str:
        names = ('m', 'kg', 's', 'A', 'K', 'mol', 'cd', 'rad', 'sr')
        values = (
            self.meters,
            self.kilograms,
            self.seconds,
            self.amperes,
            self.kelvin,
            self.moles,
            self.candela,
            self.radian,
            self.steradian,
        )
        parts = []
        for (n, d), name in zip(values, names, strict=True):
            if n == 0:
                continue
            exp = f'{n}/{d}' if d not in (0, 1) else str(n)
            parts.append(name if exp == '1' else f'{name}^{exp}')
        sf = self.scale_factor
        if not parts:
            return '' if sf == 1.0 else f'{sf:g}'
        if sf == 1.0:
            return ' '.join(parts)
        return f'{sf:g} {" ".join(parts)}'

    @classmethod
    def fromfile(cls, fh: IO[bytes]) -> ObfSiUnit:
        """Read one SI unit record from open file."""
        values = cls._FMT.unpack(fh.read(cls._FMT.size))
        fracs = [
            (int(values[i * 2]), int(values[i * 2 + 1])) for i in range(9)
        ]
        return cls(
            meters=fracs[0],
            kilograms=fracs[1],
            seconds=fracs[2],
            amperes=fracs[3],
            kelvin=fracs[4],
            moles=fracs[5],
            candela=fracs[6],
            radian=fracs[7],
            steradian=fracs[8],
            scale_factor=float(values[18]),
        )


FILE_EXTENSIONS = {
    '.obf': 'OBF files',
    '.msr': 'MSR files',
}
"""Supported file extensions of Imspector image files."""


def logger() -> logging.Logger:
    """Return logger for obffile module.

    Returns:
        Logger named ``'obffile'``.

    """
    return logging.getLogger('obffile')


def read_strn(fh: IO[bytes], length: int | None = None) -> str:
    """Read fixed-length or length-prefixed UTF-8 string from file."""
    if length is None:
        length = struct.unpack('<I', fh.read(4))[0]
    data = fh.read(length)
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        return data.decode('iso-8859-1')


def read_tag_dict(fh: IO[bytes]) -> dict[str, str]:
    """Read null-terminated key/value UTF-8 string pairs from file."""
    tag_dict: dict[str, str] = {}
    while True:
        n = struct.unpack('<I', fh.read(4))[0]
        if n == 0:
            break
        key = read_strn(fh, n)
        tag_dict[key] = read_strn(fh)
    return tag_dict


def indent(*args: Any) -> str:
    """Return joined string representations of objects with indented lines."""
    text = '\n'.join(str(arg) for arg in args)
    return '\n'.join(
        ('  ' + line if line else line) for line in text.splitlines() if line
    )[2:]


def dataclass_str(obj: Any, /) -> str:
    """Return string representation of dataclass, skipping default fields."""

    def fmt_item(val: Any, /) -> str:
        return repr(str(val)) if isinstance(val, ObfSiUnit) else repr(val)

    lines = [type(obj).__name__]
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if f.default is not dataclasses.MISSING and value == f.default:
            continue
        if (
            f.default_factory is not dataclasses.MISSING
            and value == f.default_factory()
        ):
            continue
        if isinstance(value, (list, tuple)):
            items = ', '.join(fmt_item(x) for x in value)
            brackets = '()' if isinstance(value, tuple) else '[]'
            val = f'{brackets[0]}{items}{brackets[1]}'
        else:
            val = fmt_item(value)
        lines.append(
            snipstr(f'{f.name}: {val}', 74, ellipsis='...', snipat=1.0)
        )
    return indent(*lines)


def snipstr(
    string: str,
    /,
    width: int = 79,
    *,
    snipat: float | None = None,
    ellipsis: str | None = None,
) -> str:
    """Return string cut to specified length.

    Parameters:
        string:
            String to snip.
        width:
            Maximum length of returned string.
        snipat:
            Approximate position at which to split long strings.
            Defaults to ``0.5``.
        ellipsis:
            Characters to insert between splits of long strings.
            Defaults to ``'\u2026'``.

    Examples:
        >>> snipstr('abcdefghijklmnop', 8, ellipsis='...')
        'abc...op'

    """
    if snipat is None:
        snipat = 0.5
    if ellipsis is None:
        ellipsis = '\u2026'
    esize = len(ellipsis)

    splitlines = string.splitlines()
    # TODO: finish and test multiline snip

    result = []
    for line in splitlines:
        linelen = len(line)
        if linelen <= width:
            result.append(line)
            continue

        if snipat == 1:
            split = linelen
        elif 0 < abs(snipat) < 1:
            split = math.floor(linelen * snipat)
        else:
            split = int(snipat)

        if split < 0:
            split += linelen
            split = max(split, 0)

        if esize == 0 or width < esize + 1:
            if split <= 0:
                result.append(line[-width:])
            else:
                result.append(line[:width])
        elif split <= 0:
            result.append(ellipsis + line[esize - width :])
        elif split >= linelen or width < esize + 4:
            result.append(line[: width - esize] + ellipsis)
        else:
            splitlen = linelen - width + esize
            end1 = split - splitlen // 2
            end2 = end1 + splitlen
            result.append(line[:end1] + ellipsis + line[end2:])

    return '\n'.join(result)


def askopenfilename(**kwargs: Any) -> str:
    """Return file name(s) from Tkinter's file open dialog."""
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.update()
    filenames = filedialog.askopenfilename(**kwargs)
    root.destroy()
    return filenames


def main(argv: list[str] | None = None) -> int:
    """Run command line interface.

    Preview image and metadata in specified files or all files in directory.

    ``python -m obffile file_or_directory``

    Parameters:
        argv:
            Command line arguments including program name.
            By default, use ``sys.argv``.

    Returns:
        Exit status code, ``0`` for success.

    """
    from glob import glob

    imshow: Any
    try:
        from matplotlib import pyplot
        from tifffile import imshow
    except ImportError:
        imshow = None

    xarray: Any
    try:
        import xarray
    except ImportError:
        xarray = None

    if argv is None:
        argv = sys.argv

    if len(argv) == 1:
        path = askopenfilename(
            title='Select an Imspector image file',
            filetypes=[
                (f'{desc}', f'*{ext}') for ext, desc in FILE_EXTENSIONS.items()
            ]
            + [('All files', '*')],
        )
        files = [path] if path else []
    elif '*' in argv[1]:
        files = glob(argv[1])
    elif os.path.isdir(argv[1]):
        files = [
            f
            for ext in FILE_EXTENSIONS
            for f in glob(f'{argv[1]}/**/*{ext}', recursive=True)
        ]
    else:
        files = argv[1:]

    for fname in files:
        try:
            with ObfFile(fname) as obf:
                print(obf)
                print()
                if imshow is None:
                    continue
                plotted = False
                for stack in obf.stacks:
                    im: Any
                    try:
                        if xarray is not None:
                            im = stack.asxarray()
                            data = im.data
                        else:
                            im = stack.asarray()
                            data = im
                        print(im)
                        print()
                        if data.ndim < 2:
                            continue
                        pm = (
                            'RGB'
                            if stack.dims[-1:] == ('S',)
                            else 'MINISBLACK'
                        )
                        imshow(
                            data,
                            title=repr(stack),
                            show=False,
                            photometric=pm,
                            interpolation='None',
                        )
                        plotted = True
                    except Exception as exc:
                        print(fname, exc)
                if plotted:
                    pyplot.show()
        except Exception:
            import traceback

            print('Failed to read', fname)
            traceback.print_exc()
            print()
            continue

    return 0


if __name__ == '__main__':
    sys.exit(main())
