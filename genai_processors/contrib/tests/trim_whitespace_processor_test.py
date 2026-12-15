# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for TrimWhitespaceProcessor."""

import unittest

from genai_processors import content_api
from genai_processors import streams
from genai_processors.contrib import trim_whitespace_processor


class TrimWhitespaceProcessorTest(unittest.IsolatedAsyncioTestCase):

  async def test_trims_text_parts_and_preserves_attributes(self):
    proc = trim_whitespace_processor.TrimWhitespaceProcessor()
    part = content_api.ProcessorPart(
        '  hello world\n\t ',
        role='user',
        substream_name='input',
        metadata={'source': 'unit-test'},
    )
    output = await streams.gather_stream(proc(part))
    self.assertEqual(len(output), 1)
    self.assertEqual(output[0].text, 'hello world')
    self.assertEqual(output[0].role, 'user')
    self.assertEqual(output[0].substream_name, 'input')
    self.assertEqual(output[0].metadata, {'source': 'unit-test'})

  async def test_whitespace_only_text_becomes_empty(self):
    proc = trim_whitespace_processor.TrimWhitespaceProcessor()
    part = content_api.ProcessorPart('   \n\t  ')
    output = await streams.gather_stream(proc(part))
    self.assertEqual(len(output), 1)
    self.assertEqual(output[0].text, '')

  async def test_non_text_part_unchanged(self):
    proc = trim_whitespace_processor.TrimWhitespaceProcessor()
    binary_part = content_api.ProcessorPart(
        b'  raw bytes  ', mimetype='application/octet-stream'
    )
    output = await streams.gather_stream(proc(binary_part))
    self.assertEqual(len(output), 1)
    self.assertEqual(output[0].bytes, b'  raw bytes  ')
    self.assertEqual(output[0].mimetype, 'application/octet-stream')


if __name__ == '__main__':
  unittest.main()
