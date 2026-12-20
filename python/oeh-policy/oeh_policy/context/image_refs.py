"""Stable image references in Context; resolve pixels only for a model request."""
import base64
import copy
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image

PREFIX = "oeh-image:"


class ImageReferences:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.entries = {}
        index = self.directory / "index.jsonl"
        if index.exists():
            self.entries = {row['image_ref']: row for row in
                            (json.loads(line) for line in index.read_text(encoding='utf-8').splitlines())}

    def register(self, url):
        if url.startswith(PREFIX):
            if url not in self.entries:
                raise ValueError("unknown context image reference")
            return url
        if not url.startswith('data:image/') or ';base64,' not in url:
            raise ValueError("context images require archived base64 image data")
        header, encoded = url.split(',', 1)
        data = base64.b64decode(encoded, validate=True)
        # Include the original MIME header so hydration reproduces the exact URL.
        ref = PREFIX + hashlib.sha256(header.encode() + b'\0' + data).hexdigest()
        if ref not in self.entries:
            with Image.open(io.BytesIO(data)) as source:
                size = list(source.size)
            self.directory.mkdir(parents=True, exist_ok=True)
            name = ref[len(PREFIX):] + '.image'
            (self.directory / name).write_bytes(data)
            row = {'image_ref': ref, 'asset': name, 'header': header, 'size': size,
                   'sha256': hashlib.sha256(data).hexdigest(), 'encoded_size': len(encoded)}
            with (self.directory / 'index.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')
            self.entries[ref] = row
        return ref

    def symbolize(self, value):
        if isinstance(value, list):
            return [self.symbolize(item) for item in value]
        if isinstance(value, dict):
            return {key: self.register(item) if isinstance(item, str) and
                    (key == 'image_url' or key == 'url' and value.get('type') == 'image')
                    else self.symbolize(item) for key, item in value.items()}
        return copy.deepcopy(value)

    def materialize(self, value):
        if isinstance(value, list):
            return [self.materialize(item) for item in value]
        if isinstance(value, dict):
            if value.get('type') == 'base64' and isinstance(value.get('data'), str) and value['data'].startswith(PREFIX):
                url = self.materialize_url(value['data'])
                header, data = url.split(',', 1)
                return {'type': 'base64', 'media_type': header[5:].split(';', 1)[0], 'data': data}
            return {key: self.materialize_url(item) if key in {'image_url', 'url'}
                    and isinstance(item, str) and item.startswith(PREFIX)
                    else self.materialize(item) for key, item in value.items()}
        return copy.deepcopy(value)

    def materialize_url(self, ref):
        row = self.entries[ref]
        path = (self.directory / row['asset']).resolve()
        if not path.is_relative_to(self.directory.resolve()):
            raise ValueError("context image asset is outside its archive")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError("context image content does not match its reference")
        return row['header'] + ',' + base64.b64encode(data).decode('ascii')

    def token_estimate(self, images):
        total = 0
        for item in images:
            ref = item.get('image_url', item.get('url'))
            if ref not in self.entries:
                return None
            width, height = self.entries[ref]['size']
            total += math.ceil(math.ceil(width / 32) * math.ceil(height / 32) * 1.2)
        return total
