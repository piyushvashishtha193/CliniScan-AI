"""
Background processing of consultation audio.

Single worker thread (jobs share one GPU); job state is kept in SQLite and
polled through GET /jobs/{id}.
"""

import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from app.db import repository
from app.services import pipeline

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="consultation-job")


class NoSpeech(ValueError):
    pass


def submit(audio_path, patient, language, provider, models, consent=False, db_path=None):
    job_id = uuid.uuid4().hex[:12]
    repository.create_job(job_id, patient["id"], db_path=db_path)
    _executor.submit(run_job, job_id, audio_path, patient, language, provider, models, consent, db_path)
    return job_id


def run_job(job_id, audio_path, patient, language, provider, models, consent=False, db_path=None):
    def stage(name):
        repository.update_job(job_id, status="running", stage=name, db_path=db_path)

    try:
        stage("loading models")
        start = time.perf_counter()
        result = pipeline.run_consultation(
            audio_path, models.whisper, models.diarizer, language=language, analyzer=models.analyzer,
            provider=provider, patient_name=patient["name"], on_stage=stage,
        )
        if not result.utterances:
            raise NoSpeech
        stage("saving")
        consultation_id = repository.save_consultation(
            patient["id"], result, language=language, llm_provider=provider,
            note_seconds=time.perf_counter() - start, consent=consent, db_path=db_path,
        )
        repository.update_job(job_id, status="done", stage="done", consultation_id=consultation_id,
                              error=result.note_error, db_path=db_path)
    except Exception as e:
        logger.exception("Job %s failed.", job_id)
        error = "No speech was heard in this recording." if isinstance(e, NoSpeech) else "This recording couldn't be processed. The log says why."
        repository.update_job(job_id, status="failed", error=error, db_path=db_path)
    finally:
        try:
            os.remove(audio_path)  # don't keep consultation audio around
        except OSError:
            pass
