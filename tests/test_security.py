from app.api.security import sanitize_filename


def test_sanitize_filename_removes_unsafe_chars():
    name = "Business English Conversations _ ESL Business Meeting Conversation [z-8o9sp8YIA].mp3"
    out = sanitize_filename(name)
    assert out.endswith(".mp3")
    assert "[" not in out and "]" not in out
    assert " " not in out
    assert out.startswith("Business_English_Conversations")


def test_sanitize_filename_strips_path_and_empty():
    assert sanitize_filename(r"C:\temp\..\evil.mp3") == "evil.mp3"
    assert sanitize_filename("") == ""
