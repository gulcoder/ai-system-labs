import os
from unittest.mock import MagicMock, mock_open, patch

import pytest

from src.fine_tuning import fine_tune_model, main

# Falska ID:n och modellnamn för att använda i testerna
FAKE_FILE_ID = "file-12345"
FAKE_JOB_ID = "ftjob-67890"
FAKE_MODEL_NAME = "ft:gpt-3.5-turbo:my-org:custom-name:12345678"


@pytest.fixture
def mock_openai_client():
    """
    En pytest fixture som mockar OpenAI-klienten och dess API-anrop.
    Simulerar hela flödet: filuppladdning -> jobbstart -> väntan -> slutfört.
    """
    mock_client = MagicMock()
    mock_client.files.create.return_value = MagicMock(id=FAKE_FILE_ID)
    mock_client.fine_tuning.jobs.create.return_value = MagicMock(id=FAKE_JOB_ID)

    # Standardbeteende: ett lyckat flöde
    mock_running_status = MagicMock(status="running")
    mock_succeeded_status = MagicMock(
        status="succeeded", fine_tuned_model=FAKE_MODEL_NAME
    )
    mock_client.fine_tuning.jobs.retrieve.side_effect = [
        mock_running_status,
        mock_succeeded_status,
    ]
    return mock_client


@patch("src.fine_tuning.OpenAI")
@patch("builtins.open", new_callable=mock_open, read_data="test data")
@patch("time.sleep", return_value=None)
def test_fine_tune_model_success(
    mock_sleep, mock_file_open, mock_openai_constructor, mock_openai_client
):
    """
    Testar det framgångsrika flödet av fine_tune_model.
    """
    mock_openai_constructor.return_value = mock_openai_client
    model_name = fine_tune_model("fake_api_key", "fake_path.jsonl")

    assert model_name == FAKE_MODEL_NAME
    mock_openai_constructor.assert_called_once_with(api_key="fake_api_key")
    mock_file_open.assert_called_once_with("fake_path.jsonl", "rb")
    mock_openai_client.files.create.assert_called_once()
    mock_openai_client.fine_tuning.jobs.create.assert_called_once_with(
        training_file=FAKE_FILE_ID, model="gpt-3.5-turbo"
    )
    assert mock_openai_client.fine_tuning.jobs.retrieve.call_count == 2
    mock_openai_client.fine_tuning.jobs.retrieve.assert_called_with(FAKE_JOB_ID)


@patch("src.fine_tuning.OpenAI")
@patch("builtins.open", new_callable=mock_open, read_data="test data")
@patch("time.sleep", return_value=None)
def test_fine_tune_model_failure(mock_sleep, mock_file_open, mock_openai_constructor):
    """
    Testar flödet där finjusteringen misslyckas.
    """
    mock_client = MagicMock()
    mock_client.files.create.return_value = MagicMock(id=FAKE_FILE_ID)
    mock_client.fine_tuning.jobs.create.return_value = MagicMock(id=FAKE_JOB_ID)
    mock_failed_status = MagicMock(status="failed", fine_tuned_model=None)
    mock_client.fine_tuning.jobs.retrieve.return_value = mock_failed_status
    mock_openai_constructor.return_value = mock_client

    result = fine_tune_model("fake_api_key", "fake_path.jsonl")

    assert result is None
    mock_client.fine_tuning.jobs.retrieve.assert_called_once_with(FAKE_JOB_ID)


# --- KOMPLETTERANDE TESTER FÖR 100% TÄCKNING ---


@patch("src.fine_tuning.OpenAI")
@patch("builtins.open", new_callable=mock_open, read_data="test data")
@patch("time.sleep", return_value=None)
def test_fine_tune_model_cancelled(
    mock_sleep, mock_file_open, mock_openai_constructor, mock_openai_client
):
    """
    Testar flödet där finjusteringen avbryts ('cancelled').
    Detta täcker den andra delen av "elif"-villkoret.
    """
    mock_openai_constructor.return_value = mock_openai_client

    # Justera mocken så att retrieve() returnerar 'cancelled'
    mock_running_status = MagicMock(status="running")
    mock_cancelled_status = MagicMock(status="cancelled", fine_tuned_model=None)
    mock_openai_client.fine_tuning.jobs.retrieve.side_effect = [
        mock_running_status,
        mock_cancelled_status,
    ]

    result = fine_tune_model("fake_api_key", "fake_path.jsonl")
    assert result is None
    assert mock_openai_client.fine_tuning.jobs.retrieve.call_count == 2


@patch("src.fine_tuning.fine_tune_model", return_value="en_ny_modell")
@patch("src.fine_tuning.os.getenv", return_value="en_falsk_api_nyckel")
@patch("src.fine_tuning.load_dotenv")
def test_main_function_success(mock_load_dotenv, mock_getenv, mock_fine_tune_model):
    """
    Testar main()-funktionen för att säkerställa att __main__-blocket täcks.
    Detta testar det lyckade flödet.
    """
    main()
    mock_load_dotenv.assert_called_once()
    mock_getenv.assert_called_once_with("OPENAI_API_KEY")
    mock_fine_tune_model.assert_called_once_with(
        "en_falsk_api_nyckel", "data/fine_tune.jsonl"
    )


@patch("src.fine_tuning.os.getenv", return_value=None)
@patch("src.fine_tuning.load_dotenv")
def test_main_function_no_api_key(mock_load_dotenv, mock_getenv):
    """
    Testar felhanteringen i main() när API-nyckel saknas.
    """
    with pytest.raises(ValueError, match="OPENAI_API_KEY hittades inte"):
        main()
    mock_load_dotenv.assert_called_once()
    mock_getenv.assert_called_once_with("OPENAI_API_KEY")
