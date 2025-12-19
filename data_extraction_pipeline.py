from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

from urllib.parse import urlparse, parse_qs

def get_youtube_video_id(url):
    """
    Extracts the YouTube video ID from a given YouTube URL.

    Args:
        url (str): The YouTube video URL.

    Returns:
        str or None: The video ID if found, otherwise None.
    """
    parsed_url = urlparse(url)
    if parsed_url.hostname in ('www.youtube.com', 'youtube.com'):
        # For standard watch URLs like https://www.youtube.com/watch?v=VgC4b9K-gYU
        query_params = parse_qs(parsed_url.query)
        return query_params.get('v', [None])[0]
    elif parsed_url.hostname == 'youtu.be':
        # For shortened URLs like https://youtu.be/VgC4b9K-gYU
        return parsed_url.path[1:] # Remove the leading '/'
    return None

# Example usage
youtube_url_1 = "https://www.youtube.com/watch?v=VgC4b9K-gYU&feature=youtu.be"
youtube_url_2 = "https://youtu.be/VgC4b9K-gYU"
non_youtube_url = "https://www.example.com/video/12345"

video_id_1 = get_youtube_video_id(youtube_url_1)
video_id_2 = get_youtube_video_id(youtube_url_2)
video_id_3 = get_youtube_video_id(non_youtube_url)

print(f"Video ID for '{youtube_url_1}': {video_id_1}")
print(f"Video ID for '{youtube_url_2}': {video_id_2}")
print(f"Video ID for '{non_youtube_url}': {video_id_3}")