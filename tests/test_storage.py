from app.storage import SupabaseStorage


class FakeResp:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


def test_is_not_found_handles_supabase_400_shape():
    s = SupabaseStorage.__new__(SupabaseStorage)  # bypass __init__ (no env needed)
    resp = FakeResp(400, {"statusCode": "404", "error": "not_found", "message": "Object not found"})
    assert s._is_not_found(resp) is True


def test_is_not_found_false_for_other_error():
    s = SupabaseStorage.__new__(SupabaseStorage)
    resp = FakeResp(400, {"statusCode": "400", "error": "InvalidKey", "message": "Invalid key"})
    assert s._is_not_found(resp) is False
