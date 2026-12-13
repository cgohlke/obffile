# test_obffile.py

# Copyright (c) 2025-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the distribution.
# * Neither the name of the copyright holders nor the names of any
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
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

"""Unittests for the obffile package.

::Version: 2026.12.12

"""

from __future__ import annotations

import glob
import io
import itertools
import os
import pathlib
import sys
import sysconfig
from typing import Any, Literal

import numpy
import pytest
from numpy.testing import assert_allclose
from xarray import DataArray

try:
    import fsspec
except ImportError:
    fsspec = None  # type: ignore[assignment]

import obffile
from obffile import (
    FILE_EXTENSIONS,
    ObfFile,
    ObfFileError,
    ObfFileHeader,
    ObfSiUnit,
    ObfStack,
    ObfStackFooter,
    ObfStackHeader,
    ObfStackSequence,
    __version__,
    imread,
)

HERE = pathlib.Path(os.path.dirname(__file__))
DATA = HERE / 'data'


@pytest.mark.skipif(__doc__ is None, reason='__doc__ is None')
def test_version() -> None:
    """Assert obffile versions match docstrings."""
    ver = ':Version: ' + __version__
    assert ver in __doc__
    assert ver in obffile.__doc__


class TestObfFile:
    """Test ObfFile with different file-like inputs."""

    def setup_method(self) -> None:
        self.fname = os.path.normpath(DATA / 'Test.obf')
        if not os.path.exists(self.fname):
            pytest.skip(f'{self.fname!r} not found')

    def validate(self, obf: ObfFile, name: str = 'Test.obf') -> None:
        """Assert ObfFile attributes."""
        assert not obf.filehandle.closed
        assert obf.name == name
        assert obf.header.format_version == 2
        assert repr(obf).startswith('<ObfFile ')
        assert len(obf.stacks) == 7

    def test_str(self) -> None:
        """Test ObfFile with str path."""
        file = self.fname
        with ObfFile(file) as obf:
            self.validate(obf)

    def test_pathlib(self) -> None:
        """Test ObfFile with pathlib.Path."""
        file = pathlib.Path(self.fname)
        with ObfFile(file) as obf:
            self.validate(obf)

    def test_open_file(self) -> None:
        """Test ObfFile with open binary file."""
        with open(self.fname, 'rb') as fh, ObfFile(fh) as obf:
            self.validate(obf)

    def test_bytesio(self) -> None:
        """Test ObfFile with BytesIO."""
        with open(self.fname, 'rb') as fh:
            file = io.BytesIO(fh.read())
        with ObfFile(file) as obf:
            self.validate(obf, name='BytesIO')

    @pytest.mark.skipif(fsspec is None, reason='fsspec not installed')
    def test_fsspec_openfile(self) -> None:
        """Test ObfFile with fsspec OpenFile."""
        file = fsspec.open(self.fname)
        with ObfFile(file) as obf:
            self.validate(obf)

    @pytest.mark.skipif(fsspec is None, reason='fsspec not installed')
    def test_fsspec_localfileopener(self) -> None:
        """Test ObfFile with fsspec LocalFileOpener."""
        with fsspec.open(self.fname) as file, ObfFile(file) as obf:
            self.validate(obf)


def test_not_obf() -> None:
    """Test open non-OBF file raises exceptions."""
    with pytest.raises(ObfFileError):
        imread(DATA / 'empty.bin')
    with pytest.raises(TypeError):
        imread(TypeError)  # type: ignore[call-overload]


@pytest.mark.parametrize('magic', [b'CDataStack', b'CProperty'])
def test_lavision_msr(magic: bytes) -> None:
    """Test LaVision BioTec Imspector MSR files raise ObfFileError."""
    buf = b'\xff\xfe\x00' + magic + b'\x00' * 64
    with pytest.raises(ObfFileError, match='LaVision'):
        ObfFile(io.BytesIO(buf))


def test_corrupted() -> None:
    """Test corrupted OBF files raise ObfFileError."""
    with open(DATA / 'Test.obf', 'rb') as fh:
        data = fh.read()
    stack_pos = 34

    # unsupported compression type
    buf = bytearray(data)
    buf[stack_pos + 328 : stack_pos + 332] = (2).to_bytes(4, 'little')
    with ObfFile(io.BytesIO(buf)) as obf:  # noqa: SIM117
        with pytest.raises(ObfFileError):
            obf.stacks[0].asarray()

    # cyclic stack link
    buf = bytearray(data)
    buf[stack_pos + 360 : stack_pos + 368] = stack_pos.to_bytes(8, 'little')
    with ObfFile(io.BytesIO(buf)) as obf:  # noqa: SIM117
        with pytest.raises(ObfFileError):
            _ = obf.stacks


def test_incomplete_samples_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Test warning when footer reports incomplete stack."""
    with ObfFile(DATA / 'Test.obf') as obf:
        stack = obf.stacks[0]
        stack.footer.samples_written = stack.size - 1

        with caplog.at_level('WARNING', logger='obffile'):
            stack.asarray()

    assert 'footer reports' in caplog.text
    assert 'samples written' in caplog.text


def test_short_stack_data_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test warning and zero-fill when fewer bytes can be read."""
    filename = DATA / 'openmicroscopy.org/test-v6-uncompressed.obf'
    with ObfFile(filename) as obf:
        stack = obf.stacks[0]
        original_read_into = obf._read_into
        remaining = [stack.size * stack.dtype.itemsize // 2]

        def short_read(offset: int, buffer: Any) -> int:
            size = min(len(buffer), remaining[0])
            count = original_read_into(offset, buffer[:size])
            remaining[0] -= count
            return count

        monkeypatch.setattr(obf, '_read_into', short_read)
        with caplog.at_level('WARNING', logger='obffile'):
            data = stack.asarray()

    assert 'zero-filling the remainder' in caplog.text
    assert numpy.count_nonzero(data.reshape(-1)[data.size // 2 :]) == 0


@pytest.mark.parametrize(
    'filename', ['Test.obf', 'openmicroscopy.org/test-v6-uncompressed.obf']
)
def test_writable(filename: str) -> None:
    """Test stack arrays are writable when not memory-mapped."""
    with ObfFile(DATA / filename) as obf:
        data = obf.stacks[0].asarray()
        assert data.flags.writeable
        data[0] = 0


@pytest.mark.parametrize('asxarray', [False, True])
def test_imread(asxarray: Literal[False, True]) -> None:
    """Test imread function."""
    filename = DATA / 'Test.obf'

    data = imread(filename, 5, asxarray=asxarray)
    if asxarray:
        assert isinstance(data, DataArray)
        assert data.sizes == {'T': 18, 'Z': 2, 'Y': 339, 'X': 381}
        data = data.data
    else:
        assert isinstance(data, numpy.ndarray)
    assert data.shape == (18, 2, 339, 381)
    assert data.sum(dtype=numpy.uint32) == 599991


@pytest.mark.parametrize('memmap', [False, True])
@pytest.mark.parametrize('filetype', [str, io.BytesIO])
def test_obf(memmap: Literal[False, True], filetype: Any) -> None:
    """Test OBF file."""
    filename = DATA / 'Test.obf'
    file: Any = (
        filename if filetype is str else open(filename, 'rb')  # noqa: SIM115
    )

    with ObfFile(file, mode='r+', memmap=memmap, squeeze=True) as obf:
        repr(obf)
        str(obf)
        if filetype is str:
            assert obf.filename == str(filename.name)
            assert obf.dirname == str(filename.parent)
        assert not obf.filehandle.closed
        assert obf.name == 'Test.obf'

        header = obf.header
        assert isinstance(header, ObfFileHeader)
        assert header.format_version == 2
        assert header.description == ''
        assert header.first_stack_pos == 34
        assert header.meta_data_position == 189219
        assert list(header.metadata.keys()) == [
            'ome_xml',
            'stedycon_acquisition_begin',
            'stedycon_acquisition_end',
            'stedycon_calibration',
            'stedycon_hardware_configuration',
            'stedycon_sessionstring',
        ]
        assert header.metadata['ome_xml'].startswith(
            '<?xml version="1.0" encoding="UTF-8"?>'
        )

        stacks = obf.stacks
        assert isinstance(stacks, ObfStackSequence)
        assert len(stacks) == 7

        for stack in stacks:
            assert isinstance(stack, ObfStack)
            assert stack is stacks.find(stack.name)
            repr(stack)
            str(stack)

        assert stacks.find('nonexistent') is None
        assert stacks.find('nonexistent', default='x') == 'x'  # type: ignore[comparison-overlap]
        assert len(stacks.findall('Confocal')) == 4
        assert len(stacks.findall('nonexistent')) == 0
        with pytest.raises(KeyError):
            stacks['nonexistent']
        with pytest.raises(IndexError):
            stacks[99]

        stack = stacks[0]
        assert stack.name == 'Abberior STAR RED.Confocal'
        assert stack.dtype == numpy.dtype('int16')
        assert stack.shape == (18, 2, 339, 381)
        assert stack.dims == ('T', 'Z', 'Y', 'X')
        assert stack.ndim == 4
        assert stack.sizes == {'T': 18, 'Z': 2, 'Y': 339, 'X': 381}
        assert set(stack.coords.keys()) == {'T', 'Z', 'Y', 'X'}

        shdr = stack.header
        assert isinstance(shdr, ObfStackHeader)
        assert shdr.format_version == 6
        assert shdr.rank == 4
        assert shdr.res == (381, 339, 2, 18)
        assert_allclose(
            shdr.lengths, (7.626657417e-05, 6.78050658e-05, 5e-07, 0.0)
        )
        assert_allclose(shdr.offsets, (0.0, 0.0, 1.25e-07, 0.0))
        assert shdr.data_type == 8
        assert shdr.compression_type == 1
        assert shdr.compression_level == 5
        assert shdr.name == 'Abberior STAR RED.Confocal'
        assert shdr.description == ''
        assert shdr.data_pos == 428
        assert shdr.data_length == 149454
        assert shdr.next_stack_pos == 428

        sftr = stack.footer
        assert isinstance(sftr, ObfStackFooter)
        assert sftr.labels == ['X', 'Y', 'Z', 'T']
        assert sftr.has_col_positions == (0, 0, 0, 0)
        assert sftr.num_flush_points == 1
        assert sftr.flush_block_size == 258318
        assert sftr.stack_end_disk == 152782
        assert sftr.stack_end_used_disk == 152782
        assert sftr.min_format_version == 6
        assert sftr.num_chunk_positions == 3
        assert sftr.samples_written == 203073
        assert isinstance(sftr.si_value, ObfSiUnit)
        assert str(sftr.si_value) == ''
        assert sftr.si_value.scale_factor == 1.0
        assert sftr.si_value.meters[0] == 0
        si_dims = sftr.si_dimensions
        assert all(isinstance(s, ObfSiUnit) for s in si_dims)
        assert [str(s) for s in si_dims[: shdr.rank]] == ['m', 'm', 'm', 's']
        assert si_dims[0].meters == (1, 1)  # X -> m
        assert si_dims[0].scale_factor == 1.0
        assert si_dims[3].seconds == (1, 1)  # T -> s
        assert list(sftr.tag_dictionary.keys()) == ['svi']

        attrs = stack.attrs
        assert attrs['description'] == ''
        assert attrs['si_value'] == ''
        assert attrs['si_dimensions'] == ('s', 'm', 'm', 'm')
        assert list(attrs['tag_dictionary'].keys()) == ['svi']

        data = stack.asxarray()
        assert isinstance(data, DataArray)
        assert data.shape == stack.shape
        assert data.dtype == stack.dtype
        assert data.data.sum(dtype=numpy.uint32) == 89026

        if filetype is str:
            obf.close()
            assert obf.filehandle.closed

    if filetype is not str:
        file.close()
    else:
        with pytest.raises(ValueError):
            obf = ObfFile(file, mode='abc')  # type: ignore[arg-type]


@pytest.mark.parametrize('memmap', [False, True])
def test_obf_uncompressed(memmap: Literal[False, True]) -> None:
    """Test OBF file v6 uncompressed."""
    filename = DATA / 'openmicroscopy.org/test-v6-uncompressed.obf'

    with ObfFile(filename, squeeze=True, memmap=memmap) as obf:
        repr(obf)
        str(obf)
        assert obf.filename == str(filename.name)
        assert obf.dirname == str(filename.parent)
        assert not obf.filehandle.closed
        assert obf.name == 'test-v6-uncompressed.obf'

        header = obf.header
        assert isinstance(header, ObfFileHeader)
        assert header.format_version == 2
        assert header.description == ''
        assert header.first_stack_pos == 34
        assert header.meta_data_position == 37991829
        assert list(header.metadata.keys()) == [
            'ome_xml',
            'stedycon_acquisition_begin',
            'stedycon_acquisition_end',
            'stedycon_calibration',
            'stedycon_hardware_configuration',
            'stedycon_sessionstring',
        ]
        assert header.metadata['ome_xml'].startswith(
            '<?xml version="1.0" encoding="UTF-8"?>'
        )

        stacks = obf.stacks
        assert isinstance(stacks, ObfStackSequence)
        assert len(stacks) == 4

        for stack in stacks:
            assert isinstance(stack, ObfStack)
            assert stack is stacks.find(stack.name)
            repr(stack)
            str(stack)

        stack = stacks[0]
        assert stack.name == 'Abberior STAR RED.Confocal'
        assert stack.dtype == numpy.dtype('int16')
        assert stack.shape == (18, 2, 339, 381)
        assert stack.dims == ('T', 'Z', 'Y', 'X')
        assert stack.ndim == 4
        assert stack.sizes == {'T': 18, 'Z': 2, 'Y': 339, 'X': 381}
        assert set(stack.coords.keys()) == {'T', 'Z', 'Y', 'X'}

        shdr = stack.header
        assert isinstance(shdr, ObfStackHeader)
        assert shdr.format_version == 6
        assert shdr.rank == 4
        assert shdr.res == (381, 339, 2, 18)
        assert_allclose(
            shdr.lengths, (7.626657417e-05, 6.78050658e-05, 5e-07, 0.0)
        )
        assert_allclose(shdr.offsets, (0.0, 0.0, 1.25e-07, 0.0))
        assert shdr.data_type == 8
        assert shdr.compression_type == 0
        assert shdr.compression_level == 0
        assert shdr.name == 'Abberior STAR RED.Confocal'
        assert shdr.description == ''
        assert shdr.data_pos == 428
        assert shdr.data_length == 36681572
        assert shdr.next_stack_pos == 428

        sftr = stack.footer
        assert isinstance(sftr, ObfStackFooter)
        assert sftr.labels == ['X', 'Y', 'Z', 'T']
        assert sftr.has_col_positions == (0, 0, 0, 0)
        assert sftr.num_flush_points == 0
        assert sftr.flush_block_size == 258318
        assert sftr.stack_end_disk == 36880108
        assert sftr.stack_end_used_disk == 36880108
        assert sftr.min_format_version == 6
        assert sftr.num_chunk_positions == 12204
        assert sftr.samples_written == 4649724
        assert str(sftr.si_value) == ''
        assert [str(s) for s in sftr.si_dimensions[: shdr.rank]] == [
            'm',
            'm',
            'm',
            's',
        ]
        assert list(sftr.tag_dictionary.keys()) == ['svi']

        attrs = stack.attrs
        assert attrs['description'] == ''
        assert attrs['si_value'] == ''
        assert attrs['si_dimensions'] == ('s', 'm', 'm', 'm')
        assert list(attrs['tag_dictionary'].keys()) == ['svi']

        data = stack.asxarray()
        assert isinstance(data, DataArray)
        assert data.shape == stack.shape
        assert data.dtype == stack.dtype
        assert data.data.sum(dtype=numpy.uint32) == 6540899


@pytest.mark.parametrize('memmap', [False, True])
def test_obf_v7(memmap: Literal[False, True]) -> None:
    """Test OBF file v7."""
    filename = DATA / 'image.sc-65820/2x Confocal STED .obf'

    with ObfFile(filename, mode='r+', squeeze=True, memmap=memmap) as obf:
        repr(obf)
        str(obf)
        assert obf.filename == str(filename.name)
        assert obf.dirname == str(filename.parent)
        assert not obf.filehandle.closed
        assert obf.name == '2x Confocal STED .obf'

        header = obf.header
        assert isinstance(header, ObfFileHeader)
        assert header.format_version == 2
        assert header.description == ''
        assert header.first_stack_pos == 34
        assert header.meta_data_position == 3184392
        assert list(header.metadata.keys()) == ['ome_xml']
        assert header.metadata['ome_xml'].startswith(
            '<?xml version="1.0" encoding="UTF-8"?>'
        )

        stacks = obf.stacks
        assert isinstance(stacks, ObfStackSequence)
        assert len(stacks) == 4

        for stack in stacks:
            assert isinstance(stack, ObfStack)
            assert stack is stacks.find(stack.name)
            repr(stack)
            str(stack)

        stack = stacks[0]
        assert stack.name == 'Overview 2-G1-Image 2-STAR RED'
        assert stack.dtype == numpy.dtype('int16')
        assert stack.shape == (18, 282, 201)
        assert stack.dims == ('Z', 'Y', 'X')
        assert stack.ndim == 3
        assert stack.sizes == {'Z': 18, 'Y': 282, 'X': 201}
        assert set(stack.coords.keys()) == {'Z', 'Y', 'X'}

        shdr = stack.header
        assert isinstance(shdr, ObfStackHeader)
        assert shdr.format_version == 7
        assert shdr.rank == 5
        assert shdr.res == (201, 282, 18, 1, 1)
        assert_allclose(
            shdr.lengths,
            (6.02999989548e-06, 8.4599996616e-06, 4.5000001584e-06, 1.0, 1.0),
        )
        assert_allclose(shdr.offsets, (-0.5, -0.5, -0.5, -0.5, -0.5))
        assert shdr.data_type == 8
        assert shdr.compression_type == 1
        assert shdr.compression_level == 1
        assert shdr.name == 'Overview 2-G1-Image 2-STAR RED'
        assert shdr.description == ''
        assert shdr.data_pos == 432
        assert shdr.data_length == 942970
        assert shdr.next_stack_pos == 945098

        sftr = stack.footer
        assert isinstance(sftr, ObfStackFooter)
        assert sftr.labels == ['', '', '', '', '']
        assert sftr.has_col_positions == (0, 0, 0, 0, 0)
        assert sftr.num_flush_points == 18
        assert sftr.flush_block_size == 113364
        assert sftr.stack_end_disk == 945098
        assert sftr.stack_end_used_disk == 945098
        assert sftr.min_format_version == 0
        assert sftr.num_chunk_positions == 0
        assert sftr.samples_written == 1020276
        assert str(sftr.si_value) == ''
        assert [str(s) for s in sftr.si_dimensions[: shdr.rank]] == [
            'm',
            'm',
            'm',
            '',
            '',
        ]
        assert list(sftr.tag_dictionary.keys()) == []

        attrs = stack.attrs
        assert attrs['description'] == ''
        assert attrs['si_value'] == ''
        assert attrs['si_dimensions'] == ('m', 'm', 'm')
        assert 'tag_dictionary' not in attrs

        data = stack.asxarray()
        assert isinstance(data, DataArray)
        assert data.shape == stack.shape
        assert data.dtype == stack.dtype
        assert data.data.sum(dtype=numpy.uint32) == 38935022


@pytest.mark.parametrize('memmap', [False, True])
def test_obf_lifetime(memmap: Literal[False, True]) -> None:
    """Test OBF file with lifetime data."""
    filename = DATA / 'zenodo-17039369/IMG0005_Lifetime3.obf'

    with ObfFile(filename, mode='r+', squeeze=True, memmap=memmap) as obf:
        repr(obf)
        str(obf)
        assert obf.filename == str(filename.name)
        assert obf.dirname == str(filename.parent)
        assert not obf.filehandle.closed
        assert obf.name == 'IMG0005_Lifetime3.obf'

        header = obf.header
        assert isinstance(header, ObfFileHeader)
        assert header.format_version == 2
        assert header.description == ''
        assert header.first_stack_pos == 34
        assert header.meta_data_position == 571045
        assert list(header.metadata.keys()) == [
            'ome_xml',
            'stedycon_acquisition_end',
            'stedycon_hardware_configuration',
            'stedycon_sessionstring',
            'stedycon_calibration',
            'stedycon_acquisition_begin',
        ]
        assert header.metadata['ome_xml'].startswith('<OME ')

        stacks = obf.stacks
        assert isinstance(stacks, ObfStackSequence)
        assert len(stacks) == 6

        for stack in stacks:
            assert isinstance(stack, ObfStack)
            assert stack is stacks.find(stack.name)
            repr(stack)
            str(stack)

        stack = stacks[-1]
        assert stack.name == 'STAR GREEN.Confocal.phasor'
        assert stack.dtype == numpy.complex64
        assert stack.shape == (181, 200)
        assert stack.dims == ('Y', 'X')
        assert stack.ndim == 2
        assert stack.sizes == {'Y': 181, 'X': 200}
        assert set(stack.coords.keys()) == {'Y', 'X'}

        shdr = stack.header
        assert isinstance(shdr, ObfStackHeader)
        assert shdr.format_version == 7
        assert shdr.rank == 2
        assert shdr.res == (200, 181)
        assert_allclose(shdr.lengths, (2e-05, 1.81e-05))
        assert_allclose(shdr.offsets, (0.0, 0.0))
        assert shdr.data_type == 1073741888
        assert shdr.compression_type == 1
        assert shdr.compression_level == 5
        assert shdr.name == 'STAR GREEN.Confocal.phasor'
        assert shdr.description == ''
        assert shdr.data_pos == 2372
        assert shdr.data_length == 566372
        assert shdr.next_stack_pos == 0

        sftr = stack.footer
        assert isinstance(sftr, ObfStackFooter)
        assert sftr.labels == ['X', 'Y']
        assert sftr.has_col_positions == (0, 0)
        assert sftr.num_flush_points == 1
        assert sftr.flush_block_size == 289600
        assert sftr.stack_end_disk == 571045
        assert sftr.stack_end_used_disk == 571045
        assert sftr.min_format_version == 0
        assert sftr.num_chunk_positions == 1
        assert sftr.samples_written == 36200
        assert str(sftr.si_value) == ''
        assert [str(s) for s in sftr.si_dimensions[: shdr.rank]] == ['m', 'm']
        assert list(sftr.tag_dictionary.keys()) == ['svi']

        attrs = stack.attrs
        assert attrs['description'] == ''
        assert attrs['si_value'] == ''
        assert attrs['si_dimensions'] == ('m', 'm')
        assert list(attrs['tag_dictionary'].keys()) == ['svi']

        data = stack.asxarray()
        assert isinstance(data, DataArray)
        assert data.shape == stack.shape
        assert data.dtype == stack.dtype
        assert_allclose(
            data.data.sum(dtype=numpy.complex128),
            13602.964329123497 + 15436.518050804734j,
            rtol=1e-5,
        )


@pytest.mark.parametrize('memmap', [False, True])
@pytest.mark.parametrize('squeeze', [False, True])
def test_msr_v5(
    memmap: Literal[False, True], squeeze: Literal[False, True]
) -> None:
    """Test legacy MSR header, metadata, and repeated dimension labels."""
    filename = DATA / 'msr-reader/conf01.msr'

    with ObfFile(filename, memmap=memmap, squeeze=squeeze) as obf:
        assert obf.header.format_version == 1
        assert obf.header.meta_data_position is None
        assert obf.header.metadata == {}
        assert len(obf.stacks) == 1

        stack = obf.stacks[0]
        assert stack.name == ''
        assert stack.header.format_version == 5
        assert stack.dtype == numpy.dtype('int16')
        assert stack.shape == ((1024,) if squeeze else (1, 1, 1, 1024))
        assert stack.dims == (
            ('ExpControl T',)
            if squeeze
            else ('None', 'None2', 'None3', 'ExpControl T')
        )

        footer = stack.footer
        assert footer.size == 1444
        assert footer.samples_written is None
        assert footer.num_chunk_positions is None
        assert footer.metadata_length == 648
        assert len(footer.metadata.encode('utf-8')) == 648
        assert footer.metadata.startswith('<root ')
        assert list(footer.tag_dictionary) == ['imspector']

        data = stack.asxarray()
        assert data.shape == stack.shape
        assert data.dims == stack.dims
        assert data.attrs['metadata'] == footer.metadata
        assert data.data.sum(dtype=numpy.int64) == 103794


@pytest.mark.parametrize('memmap', [False, True])
def test_msr_extended_footer(memmap: Literal[False, True]) -> None:
    """Test variable metadata is read after extended version 7 footer."""
    filename = DATA / 'msr-reader/bad44489_field_0_sted_0.msr'

    with ObfFile(filename, memmap=memmap) as obf:
        assert obf.header.format_version == 2
        assert len(obf.stacks) == 2
        assert [stack.name for stack in obf.stacks] == [
            'ATTO 594_STED {0}',
            'STAR 635P_STED {0}',
        ]
        for stack, total in zip(obf.stacks, (33612, 31714), strict=True):
            assert stack.header.format_version == 7
            assert stack.shape == (17, 110, 120)
            assert stack.dtype == numpy.dtype('int16')

            footer = stack.footer
            assert footer.size == 1528
            assert footer.labels == [
                'ExpControl X',
                'ExpControl Y',
                'ExpControl Z',
                'None',
            ]
            assert footer.metadata_length == 0
            assert footer.num_flush_points == 6
            assert len(footer.flush_positions) == 6
            assert footer.flush_positions == sorted(footer.flush_positions)
            assert footer.flush_positions[0] > 0
            assert footer.flush_positions[-1] < stack.header.data_length
            assert footer.flush_block_size == 74800
            assert list(footer.tag_dictionary) == ['imspector']
            assert footer.tag_dictionary['imspector']
            assert stack.asarray().sum(dtype=numpy.int64) == total


@pytest.mark.parametrize('memmap', [False, True])
def test_msr_mixed_dimensions(memmap: Literal[False, True]) -> None:
    """Test MSR stacks with different spatial ranks and exact name lookup."""
    filename = DATA / 'msr-reader/mesc_yoyo2_img_001.msr'

    with ObfFile(filename, memmap=memmap) as obf:
        assert len(obf.stacks) == 2
        for index, shape, dims, total in (
            (0, (250, 250), ('ExpControl Y', 'ExpControl X'), 153770),
            (
                1,
                (50, 235, 270),
                ('ExpControl Z', 'ExpControl Y', 'ExpControl X'),
                30239698,
            ),
        ):
            stack = obf.stacks[index]
            assert stack is obf.stacks[f'gfp {{{index}}}']
            assert stack.shape == shape
            assert stack.dims == dims
            assert stack.dtype == numpy.dtype('int16')
            data = stack.asxarray()
            assert data.shape == shape
            assert data.dims == dims
            for dim, size in zip(dims, shape, strict=True):
                assert data.coords[dim].shape == (size,)
            assert data.data.sum(dtype=numpy.int64) == total


def test_msr_unnamed_stacks() -> None:
    """Test MSR file with several stacks sharing empty name."""
    filename = DATA / 'msr-reader/groupa_cell01.msr'

    with ObfFile(filename) as obf:
        stacks = obf.stacks
        assert len(stacks) == 7
        assert [stack.name for stack in stacks] == [''] * 7
        assert [stack.shape for stack in stacks] == [
            (490, 450),
            (490, 450),
            (490, 450),
            (490, 450),
            (18,),
            (18,),
            (665,),
        ]
        assert stacks[-1] is stacks[6]
        assert stacks[''] is stacks[0]
        assert stacks.find('') is stacks[0]
        assert len(stacks.findall('')) == 7

        data = stacks[2].asarray()
        assert data.sum(dtype=numpy.int64) == 87279577


@pytest.mark.skipif(
    not hasattr(sys, '_is_gil_enabled'), reason='Python < 3.13'
)
def test_gil_enabled() -> None:
    """Test that GIL state is consistent with build configuration."""
    assert sys._is_gil_enabled() != sysconfig.get_config_var('Py_GIL_DISABLED')


@pytest.mark.parametrize(
    'fname',
    tuple(
        itertools.chain.from_iterable(
            glob.glob(f'**/*{ext}', root_dir=DATA, recursive=True)
            for ext in FILE_EXTENSIONS
        )
    ),
)
def test_glob(fname: str) -> None:
    """Test read all OBF files."""
    if 'defective' in fname:
        pytest.xfail(reason='file is marked defective')

    with ObfFile(DATA / fname) as obf:
        str(obf)
        for stack in obf.stacks:
            str(stack)
            data = stack.asxarray()
            assert data.shape == stack.shape
            assert data.dtype == stack.dtype


if __name__ == '__main__':
    import warnings

    # warnings.simplefilter('always')
    warnings.filterwarnings('ignore', category=ImportWarning)
    argv = sys.argv
    argv.append('--cov-report=html')
    argv.append('--cov=obffile')
    argv.append('--verbose')
    sys.exit(pytest.main(argv))
