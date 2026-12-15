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
"""PartProcessor that trims leading and trailing whitespace from text parts."""

from collections.abc import AsyncIterable

from genai_processors import content_api
from genai_processors import mime_types
from genai_processors import processor


class TrimWhitespaceProcessor(processor.PartProcessor):
  """Trims leading and trailing whitespace from incoming text ProcessorParts.

  Non-text parts are yielded unchanged.
  """

  def match(self, part: content_api.ProcessorPart) -> bool:
    """Matches only text parts."""
    return mime_types.is_text(part.mimetype)

  async def call(
      self, part: content_api.ProcessorPart
  ) -> AsyncIterable[content_api.ProcessorPartTypes]:
    """Yields a copy of the text part with leading/trailing whitespace stripped."""
    yield content_api.ProcessorPart(
        part.text.strip(),
        mimetype=part.mimetype,
        substream_name=part.substream_name,
        role=part.role,
        metadata=part.metadata,
    )
