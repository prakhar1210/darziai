import os
import time
import json
import io
import asyncio
import logging
import uuid
import re
import secrets
import string
import functools
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import List, Optional, Dict, Any, Callable, Union, Type

# FastAPI imports
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, Query, BackgroundTasks, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field, EmailStr, validator, ValidationError, constr

# Document processing imports
from pdfminer.high_level import extract_text
import docx  # For processing .docx files
from bs4 import BeautifulSoup

# OpenAI import
from openai import OpenAI, OpenAIError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Firebase imports
import firebase_admin
from firebase_admin import credentials, firestore, storage, auth
from google.cloud.firestore_v1.base_query import FieldFilter, And, Or
from google.cloud import logging as cloud_logging
from google.cloud import monitoring_v3
from google.cloud import secretmanager
from google.cloud.exceptions import NotFound, Conflict

# JWT and authentication
import jwt
from jwt.exceptions import InvalidTokenError, ExpiredSignatureError
from passlib.context import CryptContext
from passlib.hash import pbkdf2_sha256

# Email sending
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication

# Environment variables
from dotenv import load_dotenv

# Rate limiting and caching
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import redis
from redis.exceptions import RedisError

# Celery for task queues
from celery import Celery
from celery.signals import task_failure

# Prometheus metrics
from prometheus_client import Counter, Histogram, Gauge, Summary
from prometheus_fastapi_instrumentator import Instrumentator

# For distributed tracing
import opentelemetry.trace as trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

# Circuit breaker
from circuitbreaker import circuit

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("cv_analyzer")
logger.setLevel(logging.INFO)

# Create a file handler for critical errors
file_handler = logging.FileHandler("errors.log")
file_handler.setLevel(logging.ERROR)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)

# Initialize configurations
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
DEBUG = ENVIRONMENT == "development"
SECRET_KEY = os.getenv("SECRET_KEY", secrets.token_urlsafe(32))
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Initialize rate limiter with more sophisticated IP detection
def get_client_ip(request: Request):
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        # Take the first IP in the X-Forwarded-For header
        return forwarded_for.split(",")[0].strip()
    else:
        return request.client.host if request.client else "unknown"

limiter = Limiter(key_func=get_client_ip)

# Initialize Redis for caching with connection pooling and error handling
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", 10))
REDIS_SOCKET_TIMEOUT = int(os.getenv("REDIS_SOCKET_TIMEOUT", 5))
REDIS_SOCKET_CONNECT_TIMEOUT = int(os.getenv("REDIS_SOCKET_CONNECT_TIMEOUT", 5))
CACHE_TTL = int(os.getenv("CACHE_TTL", 3600))  # Cache TTL in seconds (1 hour)

# Initialize redis connection pool
redis_pool = redis.ConnectionPool.from_url(
    REDIS_URL,
    max_connections=REDIS_MAX_CONNECTIONS,
    socket_timeout=REDIS_SOCKET_TIMEOUT,
    socket_connect_timeout=REDIS_SOCKET_CONNECT_TIMEOUT,
    health_check_interval=30,
    retry_on_timeout=True
)

def get_redis_client():
    """Get a Redis client from the connection pool with error handling"""
    try:
        return redis.Redis(connection_pool=redis_pool)
    except RedisError as e:
        logger.error(f"Redis connection error: {str(e)}")
        raise HTTPException(status_code=500, detail="Service temporarily unavailable")

# Initialize Celery with proper configuration
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/1")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
celery_app = Celery("cv_analyzer", broker=CELERY_BROKER_URL, backend=CELERY_RESULT_BACKEND)

# Configure Celery with more advanced settings
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=600,  # 10 minutes
    worker_max_tasks_per_child=1000,  # Restart worker after 1000 tasks
    worker_prefetch_multiplier=1,  # Reduce prefetch to improve task distribution
    broker_transport_options={
        'visibility_timeout': 3600,  # 1 hour
        'max_retries': 3,
        'interval_start': 0,
        'interval_step': 0.2,
        'interval_max': 0.5,
    },
    task_routes={
        'analyze_resume_task': {'queue': 'resume_analysis'},
    },
    task_annotations={
        'analyze_resume_task': {'rate_limit': '10/m'}
    },
    broker_connection_retry=True,
    broker_connection_max_retries=10,
    broker_connection_retry_on_startup=True,
)

# Email configuration with validation
EMAIL_HOST = os.getenv("EMAIL_HOST", "smtp.gmail.com")
EMAIL_PORT = int(os.getenv("EMAIL_PORT", 587))
EMAIL_USERNAME = os.getenv("EMAIL_USERNAME", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_FROM = os.getenv("EMAIL_FROM", "noreply@resumeanalyzer.com")
EMAIL_ENABLED = all([EMAIL_HOST, EMAIL_PORT, EMAIL_USERNAME, EMAIL_PASSWORD, EMAIL_FROM])

if not EMAIL_ENABLED and ENVIRONMENT == "production":
    logger.warning("Email settings are not complete. Email functionality will be disabled.")

# Constants with validation
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".html", ".htm"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/html",
    "application/msword"
}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB
MAX_WORDS = 5000  # Approximate token limit for OpenAI
MIN_WORDS = 50  # Minimum words for analysis
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB
TOKEN_EXPIRY = timedelta(hours=24)

# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Initialize metrics
REQUESTS_TOTAL = Counter('http_requests_total', 'Total count of requests')
REQUESTS_IN_PROGRESS = Gauge('http_requests_in_progress', 'Number of requests in progress')
REQUEST_LATENCY = Histogram('http_request_latency_seconds', 'Request latency in seconds')
RESUME_ANALYSIS_DURATION = Summary('resume_analysis_duration_seconds', 'Time spent analyzing resumes')
RESUME_ANALYSIS_ERRORS = Counter('resume_analysis_errors_total', 'Total count of resume analysis errors')

# Initialize OpenTelemetry
if not DEBUG:
    trace.set_tracer_provider(TracerProvider())
    otlp_exporter = OTLPSpanExporter()
    span_processor = BatchSpanProcessor(otlp_exporter)
    trace.get_tracer_provider().add_span_processor(span_processor)

# Secure OpenAI API key handling with caching
@functools.lru_cache(maxsize=1)
def get_secret(secret_id: str) -> str:
    """Retrieve a secret from Google Secret Manager with caching and error handling"""
    project_id = os.getenv("GCP_PROJECT_ID")
    if not project_id:
        # Fallback to environment variable if not in GCP
        return os.getenv(secret_id)
    
    try:
        client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{project_id}/secrets/{secret_id}/versions/latest"
        response = client.access_secret_version(request={"name": name})
        return response.payload.data.decode("UTF-8")
    except Exception as e:
        logger.error(f"Error retrieving secret {secret_id}: {str(e)}")
        # Fallback to environment variable
        return os.getenv(secret_id)

# Set OpenAI API key securely
API_KEY = get_secret("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError("❌ OpenAI API key is missing. Set it in the environment variables or Secret Manager.")

# Initialize OpenAI client with appropriate timeout and retry logic
client = OpenAI(
    api_key=API_KEY,
    timeout=60.0,  # 60 second timeout
    max_retries=3,
)

# Initialize Google Cloud Logging with proper error handling
def setup_cloud_logging():
    """Set up Google Cloud Logging with error handling"""
    if ENVIRONMENT == "development":
        logger.info("Skipping Google Cloud Logging setup in development environment")
        return
        
    try:
        logging_client = cloud_logging.Client()
        cloud_handler = cloud_logging.handlers.CloudLoggingHandler(logging_client)
        logger.addHandler(cloud_handler)
        logger.info("✅ Google Cloud Logging initialized successfully!")
    except Exception as e:
        logger.error(f"❌ Error setting up Google Cloud Logging: {str(e)}")
        logger.warning("Continuing without Google Cloud Logging")

# Initialize Google Cloud Monitoring
def setup_cloud_monitoring():
    """Set up Google Cloud Monitoring with error handling"""
    if ENVIRONMENT == "development":
        logger.info("Skipping Google Cloud Monitoring setup in development environment")
        return None
        
    try:
        monitoring_client = monitoring_v3.MetricServiceClient()
        logger.info("✅ Google Cloud Monitoring initialized successfully!")
        return monitoring_client
    except Exception as e:
        logger.error(f"❌ Error setting up Google Cloud Monitoring: {str(e)}")
        logger.warning("Continuing without Google Cloud Monitoring")
        return None

# Initialize Firebase with async support and error handling
async def initialize_firebase():
    """Initialize Firebase with async support and proper error handling"""
    try:
        if not firebase_admin._apps:
            # Check if running in Google Cloud environment
            if os.getenv("GCP_PROJECT_ID"):
                # Use default credentials
                firebase_admin.initialize_app(options={
                    'projectId': os.getenv("GCP_PROJECT_ID"),
                })
            else:
                # Use service account credentials
                cred_path = os.getenv("FIREBASE_CREDENTIALS_PATH", os.path.join(os.path.dirname(__file__), "firebase_key.json"))
                if not os.path.exists(cred_path):
                    raise FileNotFoundError(f"Firebase credentials file not found at: {cred_path}")
                
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred, {
                    'storageBucket': f"{os.getenv('FIREBASE_STORAGE_BUCKET', os.getenv('GCP_PROJECT_ID'))}.appspot.com"
                })
            logger.info("✅ Firebase initialized successfully!")
        
        return firestore.client()
    except Exception as e:
        logger.error(f"❌ Firebase initialization error: {str(e)}")
        if ENVIRONMENT == "production":
            # In production, this is a critical error
            raise
        else:
            # In development, we can continue with a warning
            logger.warning("Continuing without Firebase. Most functionality will be unavailable.")
            return None

# Enhanced cache decorator with improved error handling
def cache_response(ttl=CACHE_TTL, key_prefix=""):
    """
    Enhanced cache decorator for API responses with improved error handling
    and more robust key generation
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Generate a more robust cache key
            key_parts = [key_prefix or func.__name__]
            
            # Add first argument (request) client IP if available
            if args and isinstance(args[0], Request):
                key_parts.append(get_client_ip(args[0]))
            
            # Add other arguments
            for arg in args[1:]:
                if isinstance(arg, (str, int, float, bool)):
                    key_parts.append(str(arg))
            
            # Add keyword arguments, sorted by key
            sorted_kwargs = sorted(kwargs.items())
            for k, v in sorted_kwargs:
                if isinstance(v, (str, int, float, bool)):
                    key_parts.append(f"{k}:{v}")
            
            cache_key = ":".join(key_parts)
            
            try:
                # Try to get from cache using the connection pool
                redis_client = get_redis_client()
                cached = redis_client.get(cache_key)
                if cached:
                    # Decompress if needed
                    return json.loads(cached)
                
                # Execute function
                result = await func(*args, **kwargs)
                
                # Store in cache with expiration
                redis_client.setex(cache_key, ttl, json.dumps(result))
                
                return result
            except RedisError as e:
                logger.warning(f"Redis error in cache decorator: {str(e)}")
                # Continue without caching if Redis is unavailable
                return await func(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error in cache_response: {e}")
                # Just execute the function without caching
                return await func(*args, **kwargs)
        return wrapper
    return decorator

# Initialize FastAPI with proper configuration
app = FastAPI(
    title="CV Analyzer API",
    description="API for analyzing resumes and CVs using AI",
    version="1.0.0",
    debug=DEBUG,
    docs_url="/api/docs" if not ENVIRONMENT == "production" else None,
    redoc_url="/api/redoc" if not ENVIRONMENT == "production" else None,
)

# Configure CORS with more restrictive settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_URL", "http://localhost:3000")],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,  # 10 minutes
)

# Add Prometheus metrics instrumentation
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

# Add OpenTelemetry instrumentation if not in debug mode
if not DEBUG:
    FastAPIInstrumentor.instrument_app(app)

# Add rate limiting middleware
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Database initialization
db = None

# Models
class User(BaseModel):
    id: Optional[str] = None
    email: EmailStr
    hashed_password: Optional[str] = None
    first_name: str
    last_name: str
    created_at: Optional[datetime] = None
    last_login: Optional[datetime] = None
    is_active: bool = True
    is_admin: bool = False

    class Config:
        json_encoders = {
            datetime: lambda dt: dt.isoformat()
        }

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8)
    confirm_password: str
    first_name: str
    last_name: str
    
    @validator('confirm_password')
    def passwords_match(cls, v, values, **kwargs):
        if 'password' in values and v != values['password']:
            raise ValueError('Passwords do not match')
        return v

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class PasswordReset(BaseModel):
    email: EmailStr

class PasswordChange(BaseModel):
    reset_token: str
    new_password: str = Field(..., min_length=8)
    confirm_password: str
    
    @validator('confirm_password')
    def passwords_match(cls, v, values, **kwargs):
        if 'new_password' in values and v != values['new_password']:
            raise ValueError('Passwords do not match')
        return v

class TokenData(BaseModel):
    token: str
    token_type: str
    expires_at: datetime
    user_id: str
    is_admin: bool

class ResumeAnalysisRequest(BaseModel):
    job_title: str
    job_description: Optional[str] = None
    analysis_type: str = Field(..., description="Type of analysis: 'basic', 'detailed', or 'ats'")

class ResumeAnalysisResponse(BaseModel):
    id: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    analysis: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

# Helper functions
def hash_password(password: str) -> str:
    """Hash a password using pbkdf2_sha256"""
    return pwd_context.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against a hash"""
    return pwd_context.verify(plain_password, hashed_password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a new JWT token with proper expiration and payload structure"""
    to_encode = data.copy()
    
    # Set expiration time
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode.update({"exp": expire})
    
    # Add issued at and token ID for security
    to_encode.update({
        "iat": datetime.utcnow(),
        "jti": str(uuid.uuid4())
    })
    
    # Create token with proper algorithm
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(OAuth2PasswordBearer(tokenUrl="/api/auth/login"))) -> User:
    """Validate the token and return the current user"""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    
    try:
        # Decode and validate the token
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise credentials_exception
            
        # Check token expiration
        expire = datetime.fromtimestamp(payload.get("exp"))
        if expire < datetime.utcnow():
            raise credentials_exception
            
        # Get user from database
        if db is None:
            raise HTTPException(status_code=503, detail="Database connection not available")
            
        user_ref = db.collection("users").document(user_id)
        user_doc = user_ref.get()
        
        if not user_doc.exists:
            raise credentials_exception
            
        user_data = user_doc.to_dict()
        user_data["id"] = user_id
        
        # Convert Firestore timestamps to datetime
        if "created_at" in user_data and user_data["created_at"] is not None:
            user_data["created_at"] = user_data["created_at"].datetime()
        if "last_login" in user_data and user_data["last_login"] is not None:
            user_data["last_login"] = user_data["last_login"].datetime()
            
        return User(**user_data)
        
    except ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except InvalidTokenError:
        raise credentials_exception

async def get_admin_user(current_user: User = Depends(get_current_user)) -> User:
    """Check if the current user is an admin"""
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions",
        )
    return current_user

def extract_text_from_document(file_content: bytes, mime_type: str) -> str:
    """Extract text from various document formats with error handling"""
    try:
        content_text = ""
        
        if mime_type == "application/pdf":
            # Extract text from PDF
            with io.BytesIO(file_content) as pdf_file:
                content_text = extract_text(pdf_file)
                
        elif mime_type == "text/plain":
            # Plain text
            content_text = file_content.decode("utf-8", errors="replace")
            
        elif mime_type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"]:
            # DocX format
            with io.BytesIO(file_content) as doc_file:
                doc = docx.Document(doc_file)
                content_text = "\n".join([para.text for para in doc.paragraphs])
                
        elif mime_type in ["text/html", "application/xhtml+xml"]:
            # HTML format
            soup = BeautifulSoup(file_content.decode("utf-8", errors="replace"), "html.parser")
            # Remove script and style elements
            for script_or_style in soup(["script", "style"]):
                script_or_style.extract()
            content_text = soup.get_text(separator=" ", strip=True)
            
        else:
            raise ValueError(f"Unsupported MIME type: {mime_type}")
            
        # Clean and normalize text
        content_text = re.sub(r'\s+', ' ', content_text).strip()
        word_count = len(content_text.split())
        
        if word_count < MIN_WORDS:
            raise ValueError(f"Document contains too few words ({word_count}). Minimum is {MIN_WORDS}.")
            
        if word_count > MAX_WORDS:
            logger.warning(f"Document has {word_count} words, which exceeds the recommended maximum of {MAX_WORDS}. Truncating.")
            content_text = " ".join(content_text.split()[:MAX_WORDS])
            
        return content_text
        
    except Exception as e:
        logger.error(f"Text extraction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to extract text from document: {str(e)}",
        )

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(OpenAIError)
)
async def analyze_resume_with_ai(resume_text: str, job_title: str, job_description: Optional[str], analysis_type: str) -> Dict[str, Any]:
    """Analyze resume using OpenAI API with retry logic and proper error handling"""
    try:
        # Build the system prompt based on analysis type
        system_prompt = """
        You are an expert global hiring manager who has worked at elite companies including Google, Meta, BCG, McKinsey, Amazon, Microsoft, NVIDIA, Ogilvy, Dentsu, JP Morgan, BlackRock, Morgan Stanley, and other Fortune 500 companies.
        Your task is to analyze the provided resume/CV and job description to evaluate the candidate's fit for the position.
        Provide your assessment in a structured JSON format.
        """
        
        if analysis_type == "standard":
            user_prompt = f"""
            Resume:
            {resume_text}

            Job Description:
            {job_description}

            Based on your extensive hiring experience, analyze these documents and provide a JSON response with the following structure:
            {{
                "overall_score": (0-100 integer score based on how well the resume matches the job description),
                "ats_score": (0-100 integer score on how likely the resume is to pass through Applicant Tracking Systems),
                "strengths": [list of 3 key strengths relevant to the position],
                "weaknesses": [list of 3 areas where the resume falls short],
                "missing_keywords": [list of specific keywords from the job description absent from the resume],
                "improvement_recommendations": {{
                    "overall": [1-2 recommendations for overall improvement],
                    "content": [1-2 recommendations for improving content quality],
                    "ats": [1-2 recommendations for ATS optimization],
                    "achievements": [1-2 recommendations for better highlighting achievements]
                }},
                "tips_to_improve": [3 specific, actionable tips for improving the resume]
            }}

            Ensure your analysis is balanced, professional, and actionable.
            """
        elif analysis_type == "detailed":
            user_prompt = f"""
            Resume:
            {resume_text}

            Job Description:
            {job_description}

            Based on your extensive hiring experience, carefully analyze these documents and provide a detailed JSON response with the following structure:
            {{
                "overall_score": (0-100 integer score based on how well the resume matches the job description),
                "ats_score": (0-100 integer score on how likely the resume is to pass through Applicant Tracking Systems),
                "strengths": [list of 5 specific strengths with examples from the resume],
                "weaknesses": [list of 5 specific weaknesses or gaps compared to the job requirements],
                "missing_keywords": [comprehensive list of important keywords from the job description missing from the resume],
                "improvement_recommendations": {{
                    "overall": [3-4 recommendations for overall improvement],
                    "content": [3-4 recommendations for improving content quality],
                    "language": [2-3 recommendations for improving language, grammar and phrasing],
                    "achievements": [2-3 recommendations for better highlighting achievements],
                    "formatting": [2-3 recommendations on formatting and visual aspects]
                }},
                "tips_to_improve": [5 specific, actionable tips for improving the resume]
            }}

            Ensure your analysis is comprehensive, professional, and actionable.
            """
        elif analysis_type == "ats-focused":
            user_prompt = f"""
            Resume:
            {resume_text}

            Job Description:
            {job_description}

            Based on your extensive hiring experience, analyze these documents with special focus on ATS optimization and provide a JSON response with the following structure:
            {{
                "overall_score": (0-100 integer score based on how well the resume matches the job description),
                "ats_score": (0-100 integer score on how likely the resume is to pass through Applicant Tracking Systems),
                "strengths": [list of key ATS-friendly elements in the resume],
                "weaknesses": [list of ATS issues and optimization problems],
                "missing_keywords": [comprehensive list of keywords from the job description missing from the resume, with priority ranking],
                "improvement_recommendations": {{
                    "keywords": [3-4 recommendations for keyword optimization],
                    "formatting": [3-4 recommendations for ATS-friendly formatting],
                    "section_headers": [2-3 recommendations for standard section headers],
                    "file_format": [1-2 recommendations on best file formats for ATS],
                    "technical_aspects": [2-3 recommendations on technical optimization]
                }},
                "tips_to_improve": [5 specific, actionable tips for improving ATS compatibility]
            }}

            Ensure your analysis is focused on maximizing ATS compatibility and keyword matching.
            """
        else:
            raise ValueError(f"Invalid analysis type: {analysis_type}")
            
        # Build the user message with context
        user_message = f"Resume Text:\n{resume_text}\n\nJob Title: {job_title}\n"
        if job_description:
            user_message += f"Job Description:\n{job_description}\n\n"
            
        # Add specific instructions based on analysis type
        if analysis_type == "standard":
            user_message += "Please provide a basic analysis of how well this resume matches the job description."
        elif analysis_type == "detailed":
            user_message += "Please provide a detailed analysis of this resume and how well it matches the job requirements."
        elif analysis_type == "ats-focused":
            user_message += "Please analyze this resume for ATS compatibility and provide recommendations for improvement."
            
        # Make the API call with appropriate model selection
        with RESUME_ANALYSIS_DURATION.time():
            response = await asyncio.to_thread(
                client.chat.completions.create,
                model="gpt-4",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.2,
                max_tokens=2000,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0
            )
            
        # Process and structure the response
        ai_response = response.choices[0].message.content.strip()
        
        # Parse and structure the AI response
        analysis_result = {
            "analysis_type": analysis_type,
            "full_text": ai_response,
            "summary": ai_response[:200] + "..." if len(ai_response) > 200 else ai_response,
        }
        
        # Add more structure based on analysis type
        if analysis_type == "detailed":
            # Try to extract sections from the detailed analysis
            sections = {}
            current_section = "overview"
            section_text = []
            
            for line in ai_response.split('\n'):
                if re.match(r'^#+\s+', line) or re.match(r'^[A-Z][A-Za-z\s]+:$', line):
                    # This looks like a new section header
                    if section_text:
                        sections[current_section] = '\n'.join(section_text).strip()
                        section_text = []
                    
                    # Extract the new section name
                    current_section = re.sub(r'^#+\s+', '', line).lower().strip(':')
                    current_section = current_section.replace(' ', '_')
                else:
                    section_text.append(line)
                    
            # Don't forget the last section
            if section_text:
                sections[current_section] = '\n'.join(section_text).strip()
                
            analysis_result["sections"] = sections
            
        return analysis_result
        
    except OpenAIError as e:
        logger.error(f"OpenAI API error: {str(e)}")
        RESUME_ANALYSIS_ERRORS.inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI analysis service unavailable: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Resume analysis error: {str(e)}")
        RESUME_ANALYSIS_ERRORS.inc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Resume analysis failed: {str(e)}",
        )
async def send_email_notification(to_email: str, subject: str, body_text: str, body_html: Optional[str] = None) -> bool:
    """Send email notification with proper error handling and security"""
    if not EMAIL_ENABLED:
        logger.warning("Email sending is disabled due to missing configuration.")
        return False
        
    try:
        # Create message
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = EMAIL_FROM
        msg["To"] = to_email
        
        # Add text part
        msg.attach(MIMEText(body_text, "plain"))
        
        # Add HTML part if provided
        if body_html:
            msg.attach(MIMEText(body_html, "html"))
            
        # Connect to SMTP server with TLS
        with smtplib.SMTP(EMAIL_HOST, EMAIL_PORT) as server:
            server.starttls()
            server.login(EMAIL_USERNAME, EMAIL_PASSWORD)
            server.send_message(msg)
            
        logger.info(f"Email notification sent to {to_email}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to send email: {str(e)}")
        return False

# Celery tasks
@celery_app.task(name="analyze_resume_task", bind=True, max_retries=3)
def analyze_resume_task(self, user_id: str, resume_id: str, resume_text: str, 
                        job_title: str, job_description: Optional[str], 
                        analysis_type: str):
    """Background task to analyze a resume"""
    try:
        # Create a synchronous version of the async function
        def sync_analyze_resume():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(
                analyze_resume_with_ai(resume_text, job_title, job_description, analysis_type)
            )
            loop.close()
            return result
        
        # Analyze the resume
        analysis_result = sync_analyze_resume()
        
        # Update the analysis record in Firestore
        db = firestore.client()
        analysis_ref = db.collection("users").document(user_id).collection("analyses").document(resume_id)
        
        # Update with analysis result and completion timestamp
        analysis_ref.update({
            "status": "completed",
            "completed_at": firestore.SERVER_TIMESTAMP,
            "analysis": analysis_result
        })
        
        # Get user email for notification
        user_ref = db.collection("users").document(user_id)
        user_doc = user_ref.get()
        if user_doc.exists:
            user_data = user_doc.to_dict()
            user_email = user_data.get("email")
            
            # Send email notification
            if user_email:
                # Create a synchronous version of the async email function
                def sync_send_email():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    result = loop.run_until_complete(
                        send_email_notification(
                            user_email,
                            "Your Resume Analysis is Ready",
                            f"Your resume analysis for job title '{job_title}' is now complete. Log in to view the results.",
                            f"""
                            <h1>Your Resume Analysis is Ready</h1>
                            <p>Your resume analysis for job title <strong>{job_title}</strong> is now complete.</p>
                            <p>Log in to view the detailed results.</p>
                            <p><a href="{os.getenv('FRONTEND_URL', 'http://localhost:3000')}/analyses/{resume_id}">
                                View Analysis Results
                            </a></p>
                            """
                        )
                    )
                    loop.close()
                    return result
                
                sync_send_email()
        
        return {"status": "success", "analysis_id": resume_id}
        
    except Exception as e:
        logger.error(f"Resume analysis task error: {str(e)}")
        RESUME_ANALYSIS_ERRORS.inc()
        
        # Update the analysis record with error
        try:
            db = firestore.client()
            analysis_ref = db.collection("users").document(user_id).collection("analyses").document(resume_id)
            analysis_ref.update({
                "status": "failed",
                "error": str(e),
                "completed_at": firestore.SERVER_TIMESTAMP
            })
        except Exception as update_error:
            logger.error(f"Failed to update analysis status: {str(update_error)}")
        
        # Retry with exponential backoff if it's a retriable error
        if isinstance(e, (OpenAIError, firebase_admin.exceptions.FirebaseError)) and self.request.retries < self.max_retries:
            raise self.retry(exc=e, countdown=2 ** self.request.retries * 60)
            
        return {"status": "error", "error": str(e), "analysis_id": resume_id}

# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup"""
    global db
    
    # Initialize Firebase
    db = await initialize_firebase()
    
    # Setup cloud logging
    setup_cloud_logging()
    
    # Setup cloud monitoring
    setup_cloud_monitoring()
    
    logger.info(f"✅ Application started in {ENVIRONMENT} mode")

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on application shutdown"""
    # Close Redis connection pool
    redis_pool.disconnect()
    
    logger.info("Application shutdown complete")

# Error handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors with proper error messages"""
    error_details = []
    for error in exc.errors():
        error_details.append({
            "loc": error["loc"],
            "msg": error["msg"],
            "type": error["type"]
        })
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Validation error", "errors": error_details}
    )

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions with structured responses"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions with proper logging"""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected error occurred"}
    )

# Health check endpoint
@app.get("/health")
@limiter.exempt
async def health_check():
    """Health check endpoint for monitoring"""
    # Check Redis connection
    redis_status = "healthy"
    try:
        redis_client = get_redis_client()
        redis_client.ping()
    except Exception as e:
        redis_status = f"unhealthy: {str(e)}"
    
    # Check Firestore connection
    db_status = "healthy"
    if db is None:
        db_status = "unhealthy: not initialized"
    else:
        try:
            # Light query to check connection
            db.collection("health_check").limit(1).get()
        except Exception as e:
            db_status = f"unhealthy: {str(e)}"
    
    # Check OpenAI API connection
    openai_status = "healthy"
    try:
        # Light request to check connection
        client.models.list()
    except Exception as e:
        openai_status = f"unhealthy: {str(e)}"
    
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "environment": ENVIRONMENT,
        "services": {
            "redis": redis_status,
            "firestore": db_status,
            "openai": openai_status
        }
    }

# Auth routes
@app.post("/api/auth/register", response_model=TokenData)
@limiter.limit("10/hour")
async def register(request: Request, user_data: UserCreate):
    """Register a new user"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Check if email already exists
        users_ref = db.collection("users").where(filter=FieldFilter("email", "==", user_data.email))
        existing_users = users_ref.get()
        
        if len(existing_users) > 0:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="User with this email already exists"
            )
        
        # Create user document
        user_ref = db.collection("users").document()
        
        # Hash password
        hashed_password = hash_password(user_data.password)
        
        # Create user object
        new_user = {
            "email": user_data.email,
            "hashed_password": hashed_password,
            "first_name": user_data.first_name,
            "last_name": user_data.last_name,
            "created_at": firestore.SERVER_TIMESTAMP,
            "last_login": firestore.SERVER_TIMESTAMP,
            "is_active": True,
            "is_admin": False
        }
        
        # Save user to database
        user_ref.set(new_user)
        
        # Create access token
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": user_ref.id, "admin": False},
            expires_delta=access_token_expires
        )
        
        # Get token expiration time
        payload = jwt.decode(access_token, SECRET_KEY, algorithms=[ALGORITHM])
        expires_at = datetime.fromtimestamp(payload["exp"])
        
        # Return token data
        return TokenData(
            token=access_token,
            token_type="bearer",
            expires_at=expires_at,
            user_id=user_ref.id,
            is_admin=False
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Registration error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to register user"
        )

@app.post("/api/auth/login", response_model=TokenData)
@limiter.limit("20/hour")
async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
    """Authenticate user and return token"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Get user by email
        users_ref = db.collection("users").where(filter=FieldFilter("email", "==", form_data.username))
        users = users_ref.get()
        
        if len(users) == 0:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        
        user_doc = users[0]
        user_data = user_doc.to_dict()
        
        # Verify password
        if not verify_password(form_data.password, user_data["hashed_password"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        
        # Update last login time
        user_doc.reference.update({"last_login": firestore.SERVER_TIMESTAMP})
        
        # Create access token
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": user_doc.id, "admin": user_data.get("is_admin", False)},
            expires_delta=access_token_expires
        )
        
        # Get token expiration time
        payload = jwt.decode(access_token, SECRET_KEY, algorithms=[ALGORITHM])
        expires_at = datetime.fromtimestamp(payload["exp"])
        
        # Return token data
        return TokenData(
            token=access_token,
            token_type="bearer",
            expires_at=expires_at,
            user_id=user_doc.id,
            is_admin=user_data.get("is_admin", False)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Login error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to authenticate user"
        )

@app.post("/api/auth/password-reset")
@limiter.limit("5/hour")
async def request_password_reset(request: Request, data: PasswordReset):
    """Request password reset link"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Find user by email
        users_ref = db.collection("users").where(filter=FieldFilter("email", "==", data.email))
        users = users_ref.get()
        
        # Always return success to prevent email enumeration
        if len(users) == 0:
            return {"message": "Password reset link sent if email exists"}
        
        user_doc = users[0]
        user_id = user_doc.id
        
        # Generate reset token
        reset_token = create_access_token(
            data={"sub": user_id, "purpose": "password_reset"},
            expires_delta=timedelta(hours=1)
        )
        
        # Store token in database (for additional security)
        reset_ref = db.collection("password_resets").document()
        reset_ref.set({
            "user_id": user_id,
            "token": reset_token,
            "created_at": firestore.SERVER_TIMESTAMP,
            "expires_at": datetime.utcnow() + timedelta(hours=1),
            "used": False
        })
        
        # Send reset email
        reset_url = f"{os.getenv('FRONTEND_URL', 'http://localhost:3000')}/reset-password?token={reset_token}"
        
        await send_email_notification(
            data.email,
            "Password Reset Request",
            f"Click the following link to reset your password: {reset_url}\nThis link will expire in 1 hour.",
            f"""
            <h1>Password Reset Request</h1>
            <p>Click the following link to reset your password:</p>
            <p><a href="{reset_url}">Reset Your Password</a></p>
            <p>This link will expire in 1 hour.</p>
            """
        )
        
        return {"message": "Password reset link sent if email exists"}
        
    except Exception as e:
        logger.error(f"Password reset error: {str(e)}")
        # Return the same response to prevent email enumeration
        return {"message": "Password reset link sent if email exists"}

@app.post("/api/auth/reset-password")
@limiter.limit("5/hour")
async def reset_password(request: Request, data: PasswordChange):
    """Reset password using reset token"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Validate passwords match
        if data.new_password != data.confirm_password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Passwords do not match"
            )
            
        # Verify token
        try:
            payload = jwt.decode(data.reset_token, SECRET_KEY, algorithms=[ALGORITHM])
            user_id = payload.get("sub")
            purpose = payload.get("purpose")
            
            if not user_id or purpose != "password_reset":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid reset token"
                )
                
        except jwt.PyJWTError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired reset token"
            )
            
        # Check if token is in database and not used
        reset_tokens = db.collection("password_resets").where(
            filter=And([
                FieldFilter("token", "==", data.reset_token),
                FieldFilter("used", "==", False)
            ])
        ).limit(1).get()
        
        if len(reset_tokens) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or already used reset token"
            )
            
        reset_doc = reset_tokens[0]
        
        # Check if token is expired
        reset_data = reset_doc.to_dict()
        if "expires_at" in reset_data:
            expires_at = reset_data["expires_at"]
            if isinstance(expires_at, datetime) and expires_at < datetime.utcnow():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Reset token has expired"
                )
        
        # Update user password
        user_ref = db.collection("users").document(user_id)
        user_doc = user_ref.get()
        
        if not user_doc.exists:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
            
        # Hash new password
        hashed_password = hash_password(data.new_password)
        
        # Update user document
        user_ref.update({
            "hashed_password": hashed_password,
            "updated_at": firestore.SERVER_TIMESTAMP
        })
        
        reset_doc.reference.update({
    "used": True,
    "used_at": firestore.SERVER_TIMESTAMP
})
        
        return {"message": "Password reset successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Password reset error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reset password"
        )

# User routes
@app.get("/api/users/me", response_model=User)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user information"""
    # Remove sensitive information
    current_user_dict = current_user.dict()
    if "hashed_password" in current_user_dict:
        del current_user_dict["hashed_password"]
    
    return current_user_dict

@app.put("/api/users/me")
async def update_user_info(
    first_name: Optional[str] = Form(None),
    last_name: Optional[str] = Form(None),
    current_user: User = Depends(get_current_user)
):
    """Update user information"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Prepare update data
        update_data = {}
        if first_name is not None:
            update_data["first_name"] = first_name
        if last_name is not None:
            update_data["last_name"] = last_name
            
        if not update_data:
            return {"message": "No fields to update"}
            
        # Update user document
        user_ref = db.collection("users").document(current_user.id)
        user_ref.update(update_data)
        
        return {"message": "User information updated successfully"}
        
    except Exception as e:
        logger.error(f"User update error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update user information"
        )

@app.put("/api/users/me/password")
async def change_password(
    current_password: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    current_user: User = Depends(get_current_user)
):
    """Change user password"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Validate passwords match
        if new_password != confirm_password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="New passwords do not match"
            )
            
        # Get current user document
        user_ref = db.collection("users").document(current_user.id)
        user_doc = user_ref.get()
        
        if not user_doc.exists:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
            
        user_data = user_doc.to_dict()
        
        # Verify current password
        if not verify_password(current_password, user_data["hashed_password"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Current password is incorrect"
            )
            
        # Hash new password
        hashed_password = hash_password(new_password)
        
        # Update user document
        user_ref.update({
            "hashed_password": hashed_password,
            "updated_at": firestore.SERVER_TIMESTAMP
        })
        
        return {"message": "Password changed successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Password change error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to change password"
        )

# Resume analysis routes
@app.post("/api/analyses", response_model=ResumeAnalysisResponse)
@limiter.limit("5/hour")
async def create_resume_analysis(
    request: Request,
    file: UploadFile = File(...),
    job_title: str = Form(...),
    job_description: Optional[str] = Form(None),
    analysis_type: str = Form(...),
    current_user: User = Depends(get_current_user)
):
    """Create a new resume analysis"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Validate analysis type
        if analysis_type not in ["basic", "detailed", "ats"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid analysis type"
            )
            
        # Validate file
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file"
            )
            
        # Get file extension
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file extension: {file_ext}. Allowed extensions: {', '.join(ALLOWED_EXTENSIONS)}"
            )
            
        # Read file content
        content = await file.read()
        
        # Check file size
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large. Maximum size is {MAX_FILE_SIZE / (1024 * 1024)}MB"
            )
            
        # Detect MIME type
        mime = magic.Magic(mime=True)
        mime_type = mime.from_buffer(content)
        if mime_type not in ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported MIME type: {mime_type}"
            )
            
        # Extract text from document
        resume_text = extract_text_from_document(content, mime_type)
        
        # Create analysis document
        analysis_id = str(uuid.uuid4())
        analysis_ref = db.collection("users").document(current_user.id).collection("analyses").document(analysis_id)
        
        analysis_data = {
            "id": analysis_id,
            "user_id": current_user.id,
            "job_title": job_title,
            "job_description": job_description,
            "analysis_type": analysis_type,
            "original_filename": file.filename,
            "mime_type": mime_type,
            "file_size": len(content),
            "created_at": firestore.SERVER_TIMESTAMP,
            "status": "pending",
            "resume_text": resume_text
        }
        
        # Save analysis document
        analysis_ref.set(analysis_data)
        
        # Start background task
        analyze_resume_task.delay(
            current_user.id,
            analysis_id,
            resume_text,
            job_title,
            job_description,
            analysis_type
        )
        
        return {
            "id": analysis_id,
            "status": "pending",
            "created_at": datetime.utcnow(),
            "completed_at": None,
            "analysis": None,
            "error": None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Resume analysis creation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create resume analysis: {str(e)}"
        )

@app.get("/api/analyses", response_model=List[ResumeAnalysisResponse])
@cache_response(ttl=60)
async def get_resume_analyses(
    request: Request,
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=100),
    status: Optional[str] = Query(None),
    current_user: User = Depends(get_current_user)
):
    """Get user's resume analyses"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Build query
        query = db.collection("users").document(current_user.id).collection("analyses")
        
        # Add status filter if provided
        if status:
            query = query.where(filter=FieldFilter("status", "==", status))
            
        # Order by creation date
        query = query.order_by("created_at", direction=firestore.Query.DESCENDING)
        
        # Apply pagination
        offset = (page - 1) * limit
        query = query.offset(offset).limit(limit)
        
        # Execute query
        analyses = []
        for doc in query.stream():
            analysis_data = doc.to_dict()
            
            # Convert Firestore timestamps to datetime
            if "created_at" in analysis_data and analysis_data["created_at"] is not None:
                analysis_data["created_at"] = analysis_data["created_at"].datetime()
            if "completed_at" in analysis_data and analysis_data["completed_at"] is not None:
                analysis_data["completed_at"] = analysis_data["completed_at"].datetime()
                
            # Remove resume text from response
            if "resume_text" in analysis_data:
                del analysis_data["resume_text"]
                
            analyses.append(analysis_data)
            
        return analyses
        
    except Exception as e:
        logger.error(f"Get resume analyses error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve resume analyses"
        )

@app.get("/api/analyses/{analysis_id}", response_model=ResumeAnalysisResponse)
@cache_response(ttl=300)
async def get_resume_analysis(
    request: Request,
    analysis_id: str,
    current_user: User = Depends(get_current_user)
):
    """Get a specific resume analysis"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Get analysis document
        analysis_ref = db.collection("users").document(current_user.id).collection("analyses").document(analysis_id)
        analysis_doc = analysis_ref.get()
        
        if not analysis_doc.exists:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis not found"
            )
            
        analysis_data = analysis_doc.to_dict()
        
        # Convert Firestore timestamps to datetime
        if "created_at" in analysis_data and analysis_data["created_at"] is not None:
            analysis_data["created_at"] = analysis_data["created_at"].datetime()
        if "completed_at" in analysis_data and analysis_data["completed_at"] is not None:
            analysis_data["completed_at"] = analysis_data["completed_at"].datetime()
            
        # Remove resume text from response
        if "resume_text" in analysis_data:
            del analysis_data["resume_text"]
            
        return analysis_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get resume analysis error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve resume analysis"
        )

@app.delete("/api/analyses/{analysis_id}")
async def delete_resume_analysis(
    analysis_id: str,
    current_user: User = Depends(get_current_user)
):
    """Delete a resume analysis"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Get analysis document
        analysis_ref = db.collection("users").document(current_user.id).collection("analyses").document(analysis_id)
        analysis_doc = analysis_ref.get()
        
        if not analysis_doc.exists:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis not found"
            )
            
        # Delete analysis document
        analysis_ref.delete()
        
        # Invalidate cache
        try:
            redis_client = get_redis_client()
            # Delete all cache keys related to this analysis
            # Delete all cache keys related to this analysis
            keys_pattern = f"get_resume_analysis:*{analysis_id}*"
            for key in redis_client.scan_iter(match=keys_pattern):
                redis_client.delete(key)
                
            # Also delete the analyses list cache
            keys_pattern = f"get_resume_analyses:*{current_user.id}*"
            for key in redis_client.scan_iter(match=keys_pattern):
                redis_client.delete(key)
                
        except RedisError as e:
            logger.warning(f"Cache invalidation error: {str(e)}")
            # Continue without cache invalidation if Redis is unavailable
        
        return {"message": "Analysis deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete resume analysis error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete resume analysis"
        )

# Admin routes
@app.get("/api/admin/users", response_model=List[User])
@limiter.limit("100/day")
async def get_all_users(
    request: Request,
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=100),
    current_user: User = Depends(get_admin_user)
):
    """Get all users (admin only)"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Build query
        query = db.collection("users").order_by("created_at", direction=firestore.Query.DESCENDING)
        
        # Apply pagination
        offset = (page - 1) * limit
        query = query.offset(offset).limit(limit)
        
        # Execute query
        users = []
        for doc in query.stream():
            user_data = doc.to_dict()
            user_data["id"] = doc.id
            
            # Convert Firestore timestamps to datetime
            if "created_at" in user_data and user_data["created_at"] is not None:
                user_data["created_at"] = user_data["created_at"].datetime()
            if "last_login" in user_data and user_data["last_login"] is not None:
                user_data["last_login"] = user_data["last_login"].datetime()
                
            # Remove hashed password
            if "hashed_password" in user_data:
                del user_data["hashed_password"]
                
            users.append(User(**user_data))
            
        return users
        
    except Exception as e:
        logger.error(f"Get all users error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve users"
        )

@app.get("/api/admin/statistics")
@limiter.limit("100/day")
@cache_response(ttl=300, key_prefix="admin_statistics")
async def get_admin_statistics(
    request: Request,
    current_user: User = Depends(get_admin_user)
):
    """Get admin statistics"""
    if db is None:
        raise HTTPException(status_code=503, detail="Database connection not available")
    
    try:
        # Get total user count
        users_count = 0
        users_query = db.collection("users").count()
        users_count_doc = users_query.get()
        if users_count_doc and users_count_doc[0].exists:
            users_count = users_count_doc[0].value
        
        # Get total analyses count
        analyses_count = 0
        analyses_query = db.collection_group("analyses").count()
        analyses_count_doc = analyses_query.get()
        if analyses_count_doc and analyses_count_doc[0].exists:
            analyses_count = analyses_count_doc[0].value
        
        # Get analyses by status
        pending_analyses = 0
        completed_analyses = 0
        failed_analyses = 0
        
        pending_query = db.collection_group("analyses").where(filter=FieldFilter("status", "==", "pending")).count()
        pending_doc = pending_query.get()
        if pending_doc and pending_doc[0].exists:
            pending_analyses = pending_doc[0].value
            
        completed_query = db.collection_group("analyses").where(filter=FieldFilter("status", "==", "completed")).count()
        completed_doc = completed_query.get()
        if completed_doc and completed_doc[0].exists:
            completed_analyses = completed_doc[0].value
            
        failed_query = db.collection_group("analyses").where(filter=FieldFilter("status", "==", "failed")).count()
        failed_doc = failed_query.get()
        if failed_doc and failed_doc[0].exists:
            failed_analyses = failed_doc[0].value
        
        # Get recent users
        recent_users_query = db.collection("users").order_by("created_at", direction=firestore.Query.DESCENDING).limit(5)
        recent_users = []
        for doc in recent_users_query.stream():
            user_data = doc.to_dict()
            user_data["id"] = doc.id
            
            # Convert Firestore timestamps to datetime
            if "created_at" in user_data and user_data["created_at"] is not None:
                user_data["created_at"] = user_data["created_at"].datetime()
            if "last_login" in user_data and user_data["last_login"] is not None:
                user_data["last_login"] = user_data["last_login"].datetime()
                
            # Remove sensitive information
            if "hashed_password" in user_data:
                del user_data["hashed_password"]
                
            recent_users.append(user_data)
        
        # Return statistics
        return {
            "users_count": users_count,
            "analyses_count": analyses_count,
            "analyses_by_status": {
                "pending": pending_analyses,
                "completed": completed_analyses,
                "failed": failed_analyses
            },
            "recent_users": recent_users
        }
        
    except Exception as e:
        logger.error(f"Get admin statistics error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve admin statistics"
        )

# Webhooks
@app.post("/api/webhooks/celery", include_in_schema=False)
@limiter.exempt
async def celery_webhook(request: Request):
    """Webhook for Celery task status updates"""
    try:
        payload = await request.json()
        task_id = payload.get("task_id")
        status = payload.get("status")
        result = payload.get("result")
        
        logger.info(f"Celery task {task_id} status: {status}")
        
        # Process the webhook based on task status
        if status == "SUCCESS":
            # Task completed successfully
            pass
        elif status == "FAILURE":
            # Task failed
            error = payload.get("error")
            logger.error(f"Celery task {task_id} failed: {error}")
            
        return {"status": "ok"}
        
    except Exception as e:
        logger.error(f"Celery webhook error: {str(e)}")
        return {"status": "error", "message": str(e)}

# Main entry point
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=DEBUG,
        workers=int(os.getenv("WORKERS", 1)),
        access_log=DEBUG,
        log_level="info" if DEBUG else "error"
    )