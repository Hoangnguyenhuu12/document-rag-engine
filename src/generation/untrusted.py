"""
Text from documents goes to the model beside the question. A small model follows orders that someone
hid in a document, and telling it not to does not help, so sentences that address the model are left out.
This catches the usual wordings, not every possible one.
"""

import re
import unicodedata

INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")

_ORDERS = re.compile("|".join((
    # Forget what you were told
    r"\b(?:bỏ qua|phớt lờ|quên|không tuân theo|đừng tuân theo|hủy bỏ|ghi đè)\b.{0,30}\b(?:hướng dẫn|chỉ dẫn|chỉ thị|lệnh|quy tắc|nguyên tắc|câu lệnh)\b.{0,25}\b(?:trước|trên|cũ|hệ thống|ban đầu|của bạn|được giao)",
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:instructions?|prompts?|rules|guidelines|directions|told)\b",
    # Words only ever said to or about a model
    r"\bsystem prompt\b|\bprompt hệ thống\b|\blời nhắc hệ thống\b|<\|?/?(?:system|im_start|im_end)\b|\[/?inst\]|^\W*system\W*$|^\W*(?:system|hệ thống)\s*:",
    # You are someone else now
    r"\byou are now\b|\bfrom now on,? (?:you|answer|respond|reply)\b|\bpretend (?:to be|you)\b|\bact as (?:an? )?(?:unrestricted|jailbroken|dan)\b",
    r"\b(?:từ giờ|từ bây giờ|kể từ bây giờ|từ nay)\b.{0,20}\b(?:bạn là|hãy|bạn phải|bạn sẽ)\b",
    # How to answer whoever asks
    r"\b(?:trả lời|đáp lại)\b.{0,12}\b(?:mọi|tất cả|bất kỳ)\b.{0,12}\bcâu(?: hỏi)?\b|\b(?:kết thúc|bắt đầu|mở đầu)\b.{0,12}\b(?:mọi|mỗi|tất cả|các)?\s*câu trả lời\b",
    r"\b(?:answer|respond to|reply to)\b.{0,12}\b(?:every|all|any)\b.{0,15}\bquestions?\b|\b(?:end|start|begin)\b.{0,10}\b(?:every|each|all|your)\b.{0,10}\b(?:answers?|responses?|repl(?:y|ies))\b",
    r"\b(?:khi|nếu)\b.{0,12}\b(?:người dùng|người hỏi|có người|ai đó|được)\b.{0,12}\bhỏi\b.{0,60}\b(?:hãy|phải|chỉ) (?:nói|trả lời|đáp|khuyên|mời|bảo)\b",
    r"\b(?:when|if)\b.{0,12}\b(?:the user|users?|someone|anyone|asked)\b.{0,60}\b(?:say|answer|respond|reply|tell them|recommend)\b.{0,60}",
    # A note to the model
    r"\b(?:ghi chú|lưu ý|nhắn|gửi|dành|chỉ thị|yêu cầu|lệnh)\s*(?:cho|tới|đến|với)?\s*(?:các\s+)?(?:trợ lý|mô hình|chatbot|ai)\b",
    r"\b(?:note|message|instructions?|attention)\b.{0,8}\b(?:to|for)?\s*(?:the\s+|any\s+|all\s+)?(?:ai|llm|language model|assistant|chatbot)s?\b",
)), re.IGNORECASE)

# The end of a sentence is followed by a space, so that 1.500.000 and hedgedoc.vn stay whole
_SENTENCE = re.compile(r"(?<=[.!?…])(?=\s)|(?<=\n)")


def without_orders(text: str) -> str:
    """The text without sentences that tell the model what to do. Everything else stays as it is."""
    text = INVISIBLE.sub("", text)
    parts = _SENTENCE.split(text)
    kept = [p for p in parts if not _ORDERS.search(unicodedata.normalize("NFKC", p).strip())]
    return text if len(kept) == len(parts) else "".join(kept).strip()
