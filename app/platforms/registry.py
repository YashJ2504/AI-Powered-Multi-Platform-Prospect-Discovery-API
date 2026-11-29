"""Platform registry. To add a platform: write an adapter module and add one line here."""

from app.platforms.base import PlatformAdapter
from app.platforms.email_platform import EmailAdapter
from app.platforms.facebook import FacebookAdapter
from app.platforms.google import GoogleAdapter
from app.platforms.instagram import InstagramAdapter
from app.platforms.linkedin import LinkedInAdapter
from app.platforms.threads import ThreadsAdapter
from app.platforms.whatsapp import WhatsAppAdapter
from app.platforms.x_platform import XAdapter
from app.platforms.youtube import YouTubeAdapter

PLATFORMS: list[PlatformAdapter] = [
    GoogleAdapter(),
    LinkedInAdapter(),
    XAdapter(),
    YouTubeAdapter(),
    InstagramAdapter(),
    WhatsAppAdapter(),
    FacebookAdapter(),
    EmailAdapter(),
    ThreadsAdapter(),
]
