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

import asyncio
import io
import unittest
import wave

from absl.testing import absltest
from absl.testing import parameterized
from genai_processors import content_api
from genai_processors.core import audio


class AudioTest(parameterized.TestCase, unittest.IsolatedAsyncioTestCase):

  async def test_empty(self):
    p = audio.AudioToWav()
    output = await p([]).gather()
    self.assertEmpty(output)

  @parameterized.named_parameters(
      dict(
          testcase_name='single_audio_part',
          input_parts=[
              content_api.ProcessorPart(
                  b'\x01\x02\x03\x04', mimetype='audio/l16'
              ),
          ],
          expected_framerate=24000,
          expected_readframes=b'\x01\x02\x03\x04',
      ),
      dict(
          testcase_name='single_audio_pcm_part',
          input_parts=[
              content_api.ProcessorPart(
                  b'\x01\x02\x03\x04', mimetype='audio/pcm'
              ),
          ],
          expected_framerate=24000,
          expected_readframes=b'\x01\x02\x03\x04',
      ),
      dict(
          testcase_name='multiple_audio_parts',
          input_parts=[
              content_api.ProcessorPart(b'\x01\x02', mimetype='audio/l16'),
              content_api.ProcessorPart(b'\x03\x04', mimetype='audio/l16'),
          ],
          expected_framerate=24000,
          expected_readframes=b'\x01\x02\x03\x04',
      ),
      dict(
          testcase_name='audio_with_rate',
          input_parts=[
              content_api.ProcessorPart(
                  b'\x01\x02\x03\x04', mimetype='audio/l16; rate=16000'
              ),
          ],
          expected_framerate=16000,
          expected_readframes=b'\x01\x02\x03\x04',
      ),
  )
  async def test_audio_to_wav(
      self, input_parts, expected_framerate, expected_readframes
  ):
    p = audio.AudioToWav()
    output = await p(input_parts).gather()
    self.assertLen(output, 1)
    self.assertEqual(output[0].mimetype, 'audio/wav')

    with wave.open(io.BytesIO(output[0].bytes), 'rb') as wf:
      self.assertEqual(wf.getnchannels(), 1)
      self.assertEqual(wf.getsampwidth(), 2)
      self.assertEqual(wf.getframerate(), expected_framerate)
      self.assertEqual(wf.readframes(10), expected_readframes)

  async def test_interspersed_with_non_audio(self):
    p = audio.AudioToWav()
    input_parts = [
        content_api.ProcessorPart(
            b'\x01\x02', mimetype='audio/l16; rate=16000'
        ),
        content_api.ProcessorPart('hello', mimetype='text/plain'),
        content_api.ProcessorPart(b'\x03\x04', mimetype='audio/l16; rate=8000'),
    ]
    output = await p(input_parts).gather()
    self.assertLen(output, 3)
    self.assertEqual(output[0].mimetype, 'audio/wav')
    self.assertEqual(output[1].mimetype, 'text/plain')
    self.assertEqual(output[1].text, 'hello')
    self.assertEqual(output[2].mimetype, 'audio/wav')

    with wave.open(io.BytesIO(output[0].bytes), 'rb') as wf:
      self.assertEqual(wf.getframerate(), 16000)
      self.assertEqual(wf.readframes(10), b'\x01\x02')
    with wave.open(io.BytesIO(output[2].bytes), 'rb') as wf:
      self.assertEqual(wf.getframerate(), 8000)
      self.assertEqual(wf.readframes(10), b'\x03\x04')

  async def test_non_audio_only(self):
    p = audio.AudioToWav()
    input_parts = [
        content_api.ProcessorPart('hello', mimetype='text/plain'),
        content_api.ProcessorPart('world', mimetype='text/plain'),
    ]
    output = await p(input_parts).gather()
    self.assertEqual(output, input_parts)

  async def test_reuse_after_an_input_error(self):
    convert = audio.AudioToWav()
    first = content_api.ProcessorPart(b'\x01\x02', mimetype='audio/l16')
    bad = content_api.ProcessorPart(b'bad', mimetype='audio/mpeg')
    with self.assertRaises(ValueError):
      await convert([first, bad]).gather()
    second = content_api.ProcessorPart(b'\x03\x04', mimetype='audio/l16')
    output = await convert([second]).gather()
    self.assertLen(output, 1)
    with wave.open(io.BytesIO(output[0].bytes), 'rb') as wf:
      self.assertEqual(wf.readframes(10), second.bytes)

  async def test_interleaved_calls_keep_separate_wavs(self):
    convert = audio.AudioToWav()
    ready = asyncio.Event()
    resume = asyncio.Event()
    first = content_api.ProcessorPart(b'\x01\x02', mimetype='audio/l16')
    second = content_api.ProcessorPart(b'\x03\x04', mimetype='audio/l16')

    async def interrupted():
      yield first
      ready.set()
      await resume.wait()
      yield first

    async def other():
      await ready.wait()
      try:
        return await convert([second]).gather()
      finally:
        resume.set()

    outputs = await asyncio.gather(convert(interrupted()).gather(), other())
    for parts, expected in zip(outputs, [first.bytes * 2, second.bytes]):
      self.assertLen(parts, 1)
      with wave.open(io.BytesIO(parts[0].bytes), 'rb') as wf:
        self.assertEqual(wf.readframes(10), expected)

  async def test_unsupported_audio_mimetype(self):
    p = audio.AudioToWav()
    input_parts = [
        content_api.ProcessorPart(b'\x01\x02', mimetype='audio/mpeg'),
    ]
    with self.assertRaisesRegex(
        ValueError,
        'Only audio/l16 or audio/pcm is supported. Unsupported audio'
        ' mimetype: audio/mpeg',
    ):
      await p(input_parts).gather()


if __name__ == '__main__':
  absltest.main()
