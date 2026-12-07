import dataclasses
import enum
from typing import Any, Callable, Sequence
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import dataclasses_json
from genai_processors import content_api
from genai_processors import processor
from genai_processors import streams
from genai_processors.core import genai_model
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types


@dataclasses_json.dataclass_json
@dataclasses.dataclass(frozen=True)
class Actor:
  """A test dataclass representing an actor."""

  name: str
  birth_year: int


class MovieGenre(enum.StrEnum):
  """A test enum for movie genres."""

  SCI_FI = 'SCI_FI'
  ACTION = 'ACTION'
  COMEDY = 'COMEDY'


async def async_genai_response_stream(text_chunks: list[str]):
  for chunk in text_chunks:
    yield genai_types.GenerateContentResponse.model_validate({
        'candidates': [{
            'content': {'parts': [{'text': chunk}], 'role': 'model'},
        }]
    })


class GenaiModelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'simple_inference',
          dict(),  # No specific generate_content_config
          ['Hello, world!'],
          lambda self, output: self.assertEqual(
              content_api.as_text(output), 'Hello, world!'
          ),
      ),
      (
          'streaming_inference',
          dict(),
          ['Hel', 'lo,', ' world', '!'],
          lambda self, output: self.assertEqual(
              content_api.as_text(output), 'Hello, world!'
          ),
      ),
      (
          'constrained_to_dataclass',
          dict(
              generate_content_config=genai_types.GenerateContentConfig(
                  response_mime_type='application/json',
                  response_schema=Actor,
              )
          ),
          ['{"name": "Keanu Reeves",', ' "birth_year": 1964}'],
          lambda self, output: self.assertEqual(
              output[0].get_dataclass(Actor),
              Actor(name='Keanu Reeves', birth_year=1964),
          ),
      ),
      (
          'constrained_to_list_of_dataclasses',
          dict(
              generate_content_config=genai_types.GenerateContentConfig(
                  response_mime_type='application/json',
                  response_schema=list[Actor],
              )
          ),
          ['[{"name": "A", "birth_year": 0}, {"name": "B", "birth_year": 1}]'],
          lambda self, output: (
              self.assertLen(output, 2),
              self.assertEqual(
                  output[0].get_dataclass(Actor),
                  Actor(name='A', birth_year=0),
              ),
              self.assertEqual(
                  output[1].get_dataclass(Actor),
                  Actor(name='B', birth_year=1),
              ),
          ),
      ),
      (
          'constrained_to_enum',
          dict(
              generate_content_config=genai_types.GenerateContentConfig(
                  response_mime_type='text/plain',
                  response_schema=MovieGenre,
              )
          ),
          ['"SCI_FI"'],
          lambda self, output: self.assertEqual(
              content_api.as_text(output), 'SCI_FI'
          ),
      ),
      (
          'stream_json_bypasses_parsing',
          dict(
              generate_content_config=genai_types.GenerateContentConfig(
                  response_mime_type='application/json',
                  response_schema=Actor,
              ),
              stream_json=True,
          ),
          ['{"name": "test", "birth_year": 1}'],
          lambda self, output: self.assertEqual(
              content_api.as_text(output),
              '{"name": "test", "birth_year": 1}',
          ),
      ),
  )
  @mock.patch('google.genai.client.AsyncModels.generate_content_stream')
  def test_model_processor(
      self,
      model_kwargs: dict[str, Any],
      mock_response_chunks: list[str],
      validate_output: Callable[
          ['GenaiModelTest', Sequence[content_api.ProcessorPart]], None
      ],
      mock_generate_stream,
  ):
    mock_generate_stream.return_value = async_genai_response_stream(
        mock_response_chunks
    )

    model = genai_model.GenaiModel(
        api_key='unused', model_name='gemini-1.5-pro', **model_kwargs
    )

    output = processor.apply_sync(model, 'Test prompt')
    mock_generate_stream.assert_called_once()
    validate_output(self, output)

  @mock.patch('google.genai.client.AsyncModels.generate_content_stream')
  def test_multi_turn_chat_roles(self, mock_generate_stream):
    mock_generate_stream.return_value = async_genai_response_stream(
        ['response']
    )
    model = genai_model.GenaiModel(
        api_key='unused', model_name='gemini-1.5-pro'
    )

    chat_history = [
        content_api.ProcessorPart('Hello', role='user'),
        content_api.ProcessorPart('Hi there!', role='model'),
        content_api.ProcessorPart('How are you?', role='user'),
    ]
    processor.apply_sync(model, chat_history)

    mock_generate_stream.assert_called_once()
    passed_contents = mock_generate_stream.call_args.kwargs['contents']
    self.assertLen(passed_contents, 3)
    self.assertEqual(passed_contents[0].role, 'user')
    self.assertEqual(passed_contents[1].role, 'model')
    self.assertEqual(passed_contents[2].role, 'user')

  @mock.patch('google.genai.client.AsyncModels.generate_content_stream')
  def test_multi_part_turn(self, mock_generate_stream):
    mock_generate_stream.return_value = async_genai_response_stream(
        ['response']
    )
    model = genai_model.GenaiModel(
        api_key='unused', model_name='gemini-1.5-pro'
    )

    input_parts = [
        content_api.ProcessorPart(
            b'imagedata', mimetype='image/png', role='user'
        ),
        content_api.ProcessorPart('what is this image?', role='user'),
    ]
    processor.apply_sync(model, input_parts)

    mock_generate_stream.assert_called_once()
    passed_contents = mock_generate_stream.call_args.kwargs['contents']
    self.assertLen(passed_contents, 1)  # Only one turn.
    self.assertLen(passed_contents[0].parts, 2)  # Both parts should be there.
    self.assertEqual(passed_contents[0].parts[0].inline_data.data, b'imagedata')
    self.assertEqual(passed_contents[0].parts[1].text, 'what is this image?')

  @mock.patch('asyncio.sleep')
  @mock.patch('google.genai.client.AsyncModels.generate_content_stream')
  def test_generate_with_retry(self, mock_generate_stream, mock_sleep):
    call_count = 0

    async def fail_then_succeed_stream(*_unused_args, **_unused_kwargs):
      nonlocal call_count
      call_count += 1
      if call_count == 1:
        async def fail_gen():
          yield genai_types.GenerateContentResponse.model_validate({
              'candidates': [{
                  'content': {'parts': [{'text': 'Part 1 '}], 'role': 'model'},
              }]
          })
          raise genai_errors.APIError(
              500, {'error': {'message': 'Transient error'}}
          )
        return fail_gen()
      else:
        async def succeed_gen():
          yield genai_types.GenerateContentResponse.model_validate({
              'candidates': [{
                  'content': {'parts': [{'text': 'Part 2'}], 'role': 'model'},
              }]
          })
        return succeed_gen()

    mock_generate_stream.side_effect = fail_then_succeed_stream

    model = genai_model.GenaiModel(
        api_key='unused', model_name='gemini-1.5-pro'
    )

    output = processor.apply_sync(model, 'Test prompt')

    self.assertEqual(content_api.as_text(output), 'Part 1 Part 2')
    self.assertEqual(call_count, 2)
    mock_sleep.assert_called_once()

  @mock.patch('asyncio.sleep')
  @mock.patch('google.genai.client.AsyncModels.generate_content_stream')
  def test_retry_on_529(self, mock_generate_stream, mock_sleep):
    call_count = 0

    async def fail_529_then_succeed(*_unused_args, **_unused_kwargs):
      nonlocal call_count
      call_count += 1
      if call_count == 1:
        raise genai_errors.APIError(
            529, {'error': {'message': 'Service overloaded'}}
        )
      return async_genai_response_stream(['Recovered'])

    mock_generate_stream.side_effect = fail_529_then_succeed

    model = genai_model.GenaiModel(
        api_key='unused',
        model_name='gemini-1.5-pro',
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=3)
        ),
    )

    output = processor.apply_sync(model, 'Test prompt')

    self.assertEqual(content_api.as_text(output), 'Recovered')
    self.assertEqual(call_count, 2)
    mock_sleep.assert_called_once()

  @mock.patch('asyncio.sleep')
  @mock.patch('google.genai.client.AsyncModels.generate_content_stream')
  def test_non_retriable_error_not_retried(
      self, mock_generate_stream, mock_sleep
  ):
    mock_generate_stream.side_effect = genai_errors.APIError(
        400, {'error': {'message': 'Invalid argument'}}
    )

    model = genai_model.GenaiModel(
        api_key='unused',
        model_name='gemini-1.5-pro',
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=3)
        ),
    )

    with self.assertRaises(genai_errors.APIError) as ctx:
      processor.apply_sync(model, 'Test prompt')

    self.assertEqual(ctx.exception.code, 400)
    mock_generate_stream.assert_called_once()
    mock_sleep.assert_not_called()


class ImagePreprocessTest(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    super().setUp()
    self.mock_client = mock.MagicMock(spec=genai.client.Client)
    self.mock_upload = mock.MagicMock()
    self.mock_delete = mock.MagicMock()
    self.mock_client.files.upload = self.mock_upload
    self.mock_client.files.delete = self.mock_delete
    self.mock_file1 = genai_types.File(
        name='file1', mime_type='image/png', uri='uri1'
    )
    self.mock_file2 = genai_types.File(
        name='file2', mime_type='image/png', uri='uri2'
    )
    self.mock_file2.name = 'file2'
    self.mock_upload.side_effect = [self.mock_file1, self.mock_file2]
    self.enterContext(
        mock.patch.object(
            genai.client,
            'Client',
            autospec=True,
            return_value=self.mock_client,
        )
    )

  async def test_image_deletion(self):

    preprocess = genai_model.ImagePreprocess(api_key='unused', ttl_secs=0.4)

    # Delay in the stream ensures the first image will be deleted while the
    # second should still be around when the stream ends.
    input_stream = streams.stream_content(
        [
            content_api.ProcessorPart(b'img1', mimetype='image/png'),
            content_api.ProcessorPart(b'img2', mimetype='image/png'),
        ],
        delay_end=False,
        with_delay_sec=0.5,
    )

    output = await preprocess.to_processor()(input_stream).gather()
    expected_output = content_api.ProcessorContent([
        content_api.ProcessorPart(self.mock_file1),
        content_api.ProcessorPart(self.mock_file2),
    ])
    self.assertEqual(output, expected_output)
    self.mock_delete.assert_called_once_with(name='file1')


if __name__ == '__main__':
  absltest.main()
