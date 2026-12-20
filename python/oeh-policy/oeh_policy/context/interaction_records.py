"""Context-only append journal; payloads are immutable, image references symbolic."""
import copy
import hashlib
import json
import os
from pathlib import Path


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class InteractionRecords:
    def __init__(self, directory, episode_id, *, artifact_root=None):
        self.directory = Path(directory)
        self.episode_id = episode_id
        self.artifact_root = Path(artifact_root) if artifact_root is not None else self.directory
        self.path = self.directory / 'index.jsonl'
        self.rows = []
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b'\n'):
                raise ValueError('incomplete context journal')
            for line in raw.splitlines():
                row = json.loads(line)
                if row['episode_id'] != episode_id or row['sequence'] != len(self.rows):
                    raise ValueError('context journal identity/sequence mismatch')
                self.payload(row)
                self.rows.append(row)

    def payload(self, row):
        for reference in row.get('source_refs', []):
            source = (self.artifact_root / reference['path']).resolve()
            if not source.is_relative_to(self.artifact_root.resolve()):
                raise ValueError('context source outside archive')
            if hashlib.sha256(source.read_bytes()).hexdigest() != reference['sha256']:
                raise ValueError('context source checksum mismatch')
        path = (self.directory / row['payload_ref']).resolve()
        if not path.is_relative_to(self.directory.resolve()):
            raise ValueError('context payload outside archive')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['payload_sha256']:
            raise ValueError('context payload checksum mismatch')
        return json.loads(raw)

    def append(self, kind, payload, *, epoch, request_id=None, call_id=None, operation_id=None,
               sim_time_s=None, source_refs=()):
        data = encoded(payload)
        digest = hashlib.sha256(data).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / (digest + '.json')
        if target.exists() and target.read_bytes() != data:
            raise ValueError('existing context payload is corrupted')
        if not target.exists():
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                if stream.write(data) != len(data):
                    raise OSError('incomplete context payload')
                stream.flush(); os.fsync(stream.fileno())
            temporary.replace(target)
        row = {'schema': 'oeh.context-interaction.v1', 'episode_id': self.episode_id,
               'sequence': len(self.rows), 'epoch': epoch, 'kind': kind, 'request_id': request_id,
               'call_id': call_id, 'operation_id': operation_id, 'sim_time_s': sim_time_s,
               'source_refs': list(source_refs), 'payload_ref': target.name, 'payload_sha256': digest}
        line = encoded(row) + b'\n'
        with self.path.open('ab') as stream:
            if stream.write(line) != len(line):
                raise OSError('incomplete context journal append')
            stream.flush(); os.fsync(stream.fileno())
        self.rows.append(row)
        return copy.deepcopy(row)

    def read(self, *, cutoff=None, **matches):
        cutoff = len(self.rows) - 1 if cutoff is None else cutoff
        return [{**copy.deepcopy(row), 'payload': self.payload(row)} for row in self.rows
                if row['sequence'] <= cutoff and all(row.get(k) == v for k, v in matches.items())]
