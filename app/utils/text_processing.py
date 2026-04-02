import re

class TextPreprocessor:
    def __init__(self):
        pass


    def clean_text(self, text: str) -> str:
        text = text.strip()

       
        text = re.sub(r"\s+", " ", text)

        
        text = re.sub(r"(.)\1{2,}", r"\1", text)

        return text


    def normalize_arabic(self, text: str) -> str:
        text = re.sub(r"[إأآا]", "ا", text)
        text = re.sub(r"ى", "ي", text)
        text = re.sub(r"ؤ", "ء", text)
        text = re.sub(r"ئ", "ء", text)
        text = re.sub(r"ة", "ه", text)
        text = re.sub(r"ـ", "", text)  
        return text

    def remove_diacritics(self, text: str) -> str:
        arabic_diacritics = re.compile("""
            ّ|َ|ً|ُ|ٌ|ِ|ٍ|ْ|ـ
        """, re.VERBOSE)
        return re.sub(arabic_diacritics, '', text)

 
    def normalize_emojis(self, text: str) -> str:
        
        return re.sub(r"(.)\1{2,}", r"\1", text)

   
    def process(self, text: str) -> str:
        if not text:
            return ""

        text = self.clean_text(text)
        text = self.normalize_emojis(text)

        
        if re.search(r'[\u0600-\u06FF]', text):
            text = self.remove_diacritics(text)
            text = self.normalize_arabic(text)

        return text