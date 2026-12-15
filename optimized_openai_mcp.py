#!/usr/bin/env python3
"""
MongoDB MCP Backend - Enhanced Version with OpenAI Integration
Fixed timeout handling and JSON-RPC communication for better performance
Added machine-specific query endpoint
"""

import os
import json
import asyncio
import re
import datetime
import time
from typing import Dict, Any, Optional, List, Tuple
from fastapi import FastAPI, HTTPException, Depends, Path
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import uvicorn
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# OpenAI client initialization
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise RuntimeError("OPENAI_API_KEY environment variable not set.")
openai_client = OpenAI(api_key=openai_api_key)


class QueryRequest(BaseModel):
    prompt: str
    collection: Optional[str] = None
    timezone: Optional[str] = "Asia/Kolkata"  # Default to IST


class MachineQueryRequest(BaseModel):
    prompt: str
    collection: Optional[str] = None
    timezone: Optional[str] = "Asia/Kolkata"  # Default to IST


class QueryResponse(BaseModel):
    success: bool
    data: Any = None
    error: Optional[str] = None
    execution_time: Optional[float] = None


class QueryAnalyzer:
    """Analyzes user queries to determine intent and collection"""

    # Collection keywords mapping
    # Enhanced Collection keywords mapping
    COLLECTION_KEYWORDS = {
        'order': {
            'primary': ['order', 'brew', 'made', 'coffee', 'sale', 'drink', 'product', 'beverage'],
            'drinks': ['americano', 'cappuccino', 'latte', 'espresso', 'mocha', 'fizz', 'mango', 'tea'],
            'metrics': ['popular', 'top', 'most', 'best', 'favorite', 'count', 'how many', 'sold', 'revenue'],
            'actions': ['purchase', 'buy', 'serve', 'prepare', 'make']
        },
        'state': {
            'primary': ['state', 'status', 'condition', 'health', 'maintenance', 'operational', 'connection',
                        'connectivity', 'issue', 'active', 'inactive', 'device', 'inactivity'],
            'components': [
                # Bean hoppers
                'bean', 'hopper', 'beans', 'missing beans', 'empty hopper',
                # Doors and access
                'door', 'open door', 'door open', 'access',
                # Waste management
                'dreg', 'bin', 'waste', 'tray', 'full bin', 'empty bin', 'dreg bin', 'waste tray',
                # Cleaning states
                'clean', 'cleaning', 'needs cleaning', 'maintenance required',
                # Connection states
                'connected', 'disconnected', 'device', 'connection', 'timeout', 'module', 'connectivity', 'connected ',
                'connection status', 'active', 'inactive'
            ],
            'conditions': [
                'empty', 'full', 'missing', 'open', 'closed', 'connected', 'disconnected',
                'available', 'unavailable', 'ready', 'busy', 'idle'
            ],
            'actions': ['clean', 'empty', 'fill', 'service', 'replace', 'check', 'close', 'connect']
        },
        'machine_status': {
            'primary': ['online', 'offline', 'network', 'available', 'machine status'],
            'states': ['waiting', 'running', 'up', 'down', 'status'],
            'connectivity': ['network', 'wifi', 'internet', 'communication', 'link']
        },
        'error': {
            'primary': ['error', 'fault', 'issue', 'problem', 'trouble', 'malfunction', 'failure'],
            'components': [
                # Piston errors
                'piston', 'bottom piston', 'top piston', 'piston slide', 'piston error',
                # Temperature and sensors
                'temperature', 'temp', 'sensor', 'brewer temp', 'pre-heater', 'steamer',
                'out of range', 'temperature range', 'sensor error', 'heating',
                # Pumps and water system
                'pump', 'drain pump', 'water', 'flow', 'water flow', 'water missing',
                'drainage', 'pump error', 'water system',
                # Mechanical components
                'brewer', 'group', 'scraper', 'brewer group', 'missing group',
                # System components
                'boot', 'door', 'interface', 'userinterface', 'external',
                'file system', 'journal', 'sd card', 'card', 'format',
                # General system
                'system', 'hardware', 'software', 'mechanical', 'electrical'
            ],
            'severity': ['critical', 'warning', 'alert', 'failure', 'major', 'minor'],
            'troubleshooting': ['debug', 'diagnose', 'fix', 'resolve', 'repair', 'troubleshoot'],
            'types': [
                'boot error', 'format issue', 'journal issue', 'range error',
                'slide error', 'flow error', 'system error'
            ]
        },
    }

    # Time-related keywords
    TIME_KEYWORDS = {
        'recent': ['recent', 'latest', 'last', 'new', 'current'],
        'today': ['today', 'now', 'current day'],
        'yesterday': ['yesterday', 'prev day', 'previous day'],
        'period': ['days', 'weeks', 'months', 'hours', 'minutes'],
        'range': ['between', 'from', 'to', 'during', 'in the last', 'past']
    }

    # Query intent keywords
    INTENT_KEYWORDS = {
        'aggregation': ['most', 'least', 'top', 'bottom', 'popular', 'count', 'total', 'sum', 'average','find', 'show', 'list', 'display'],
        'insights': ['insight', 'trend', 'pattern', 'analysis', 'summary', 'overview'],
        'charts': ['chart', 'graph', 'plot', 'visual', 'dashboard', 'report'],
        'comparison': ['compare', 'vs', 'versus', 'difference', 'better', 'worse'],
        'search': ['get',  'search','latest','recent'],
        'filter': ['where', 'with', 'having', 'contains', 'like', 'equals']
    }

    @staticmethod
    def get_collection_from_prompt(prompt: str) -> str:
        """Determine the collection based on the prompt using keyword scoring."""
        prompt_lower = prompt.lower()
        scores = {}
        for collection, keyword_groups in QueryAnalyzer.COLLECTION_KEYWORDS.items():
            score = 0
            for group_name, keywords in keyword_groups.items():
                for keyword in keywords:
                    if keyword in prompt_lower:
                        weight = 3 if group_name == 'primary' else 1
                        score += weight
            scores[collection] = score
        try:
            if scores and len(scores) > 0:
                best_collection = max(scores, key=lambda k: scores[k])
                if scores[best_collection] > 0:
                    logger.info(f"Collection detection scores: {scores} -> {best_collection}")
                    return best_collection
        except Exception as e:
            logger.warning(f"Collection detection error: {e}, scores: {scores}")
        return 'order'  # Default fallback

    @classmethod
    def detect_collection(cls, prompt: str) -> str:
        """Legacy method, now uses get_collection_from_prompt."""
        return cls.get_collection_from_prompt(prompt)

    # @classmethod
    # def detect_time_context(cls, prompt: str) -> Dict[str, Any]:
    #     """Detect time-related context in the prompt"""
    #     prompt_lower = prompt.lower()
    #     time_context = {}
    #
    #     # Map written numbers to digits
    #     number_words = {
    #         'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
    #         'nine': 9, 'ten': 10,
    #         'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17,
    #         'eighteen': 18, 'nineteen': 19, 'twenty': 20,
    #         'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
    #         'hundred': 100
    #     }
    #
    #     for category, keywords in cls.TIME_KEYWORDS.items():
    #         if any(keyword in prompt_lower for keyword in keywords):
    #             time_context[category] = True
    #
    #     # Handle common time phrases first (before numbered patterns)
    #     common_time_phrases = {
    #         'last week': ('last_n_weeks', 1),
    #         'last month': ('last_n_months', 1),
    #         'last year': ('last_n_years', 1),
    #         'last hour': ('last_n_hours', 1),
    #         'last day': ('last_n_days', 1),
    #         'this week': ('current_week', True),  # Current calendar week
    #         'this month': ('current_month', True),  # Current calendar month
    #         'current month': ('current_month', True),  # Current calendar month
    #         'current week': ('current_week', True),  # Current calendar week
    #         'past week': ('last_n_weeks', 1),
    #         'past month': ('last_n_months', 1),
    #         'previous week': ('last_n_weeks', 1),
    #         'previous month': ('last_n_months', 1),
    #     }
    #
    #     for phrase, (key, value) in common_time_phrases.items():
    #         if phrase in prompt_lower:
    #             time_context[key] = value
    #             logger.info(f"🕒 Detected time phrase: '{phrase}' -> {key}: {value}")
    #             break  # Use the first match to avoid conflicts
    #
    #     # Extract specific time periods with numbers (only if no common phrase was found)
    #     if not any(key.startswith('last_n_') or key.startswith('current_') for key in time_context.keys()):
    #         time_patterns = {
    #         'last_n_minutes': r'last\s+(\d+)\s+minutes?',
    #         'last_n_hours': r'last\s+(\d+)\s+hours?',
    #         'last_n_days': r'last\s+(\d+)\s+days?',
    #         'last_n_weeks': r'last\s+(\d+)\s+weeks?',
    #         'last_n_months': r'last\s+(\d+)\s+months?',
    #         'last_n_years': r'last\s+(\d+)\s+years?',
    #         }
    #
    #         for pattern_name, pattern in time_patterns.items():
    #             match = re.search(pattern, prompt_lower)
    #             if match:
    #                 time_context[pattern_name] = int(match.group(1))
    #                 logger.info(f"🕒 Detected numbered time: {pattern_name}: {match.group(1)}")
    #                 break
    #
    #         # Extract specific time periods (written numbers) - only if no numeric match
    #         if not any(key.startswith('last_n_') or key.startswith('current_') for key in time_context.keys()):
    #             time_patterns_words = {
    #                 'last_n_days': r'last\s+([a-z]+)\s+days?',
    #                 'last_n_weeks': r'last\s+([a-z]+)\s+weeks?',
    #                 'last_n_months': r'last\s+([a-z]+)\s+months?',
    #                 'last_n_hours': r'last\s+([a-z]+)\s+hours?'
    #             }
    #             for pattern_name, pattern in time_patterns_words.items():
    #                 match = re.search(pattern, prompt_lower)
    #                 if match:
    #                     word = match.group(1)
    #                     if word in number_words:
    #                         time_context[pattern_name] = number_words[word]
    #                         logger.info(f"🕒 Detected word-based time: {pattern_name}: {word} -> {number_words[word]}")
    #                         break
    #
    #     return time_context

    @classmethod
    def detect_time_context(cls, prompt: str) -> Dict[str, Any]:
        """Detect time-related context in the prompt"""
        prompt_lower = prompt.lower()
        time_context = {}

        # Map written numbers to digits
        number_words = {
            'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
            'nine': 9, 'ten': 10,
            'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17,
            'eighteen': 18, 'nineteen': 19, 'twenty': 20,
            'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
            'hundred': 100
        }

        for category, keywords in cls.TIME_KEYWORDS.items():
            if any(keyword in prompt_lower for keyword in keywords):
                time_context[category] = True

        # Handle common time phrases first (before numbered patterns)
        common_time_phrases = {
            'last 7 days': ('last_7_days', True),  # Today - last 7 days (8 days total)
            'last seven days': ('last_7_days', True),  # Alternative phrasing
            'last week': ('last_week', True),  # Previous Monday to Sunday
            'last month': ('last_n_months', 1),
            'last year': ('last_n_years', 1),
            'last hour': ('last_n_hours', 1),
            'last day': ('last_n_days', 1),
            'this week': ('current_week', True),  # Current calendar week
            'this month': ('current_month', True),  # Current calendar month
            'current month': ('current_month', True),  # Current calendar month
            'current week': ('current_week', True),  # Current calendar week
            'past week': ('last_week', True),  # Previous Monday to Sunday
            'past month': ('last_n_months', 1),
            'previous week': ('last_week', True),  # Previous Monday to Sunday
            'previous month': ('last_n_months', 1),
        }

        for phrase, (key, value) in common_time_phrases.items():
            if phrase in prompt_lower:
                time_context[key] = value
                logger.info(f"🕒 Detected time phrase: '{phrase}' -> {key}: {value}")
                break  # Use the first match to avoid conflicts

        # Extract specific time periods with numbers (only if no common phrase was found)
        if not any(
                key.startswith('last_n_') or key.startswith('current_') or key in ['last_7_days', 'last_week'] for key
                in time_context.keys()):
            time_patterns = {
                'last_n_minutes': r'last\s+(\d+)\s+minutes?',
                'last_n_hours': r'last\s+(\d+)\s+hours?',
                'last_n_days': r'last\s+(\d+)\s+days?',
                'last_n_weeks': r'last\s+(\d+)\s+weeks?',
                'last_n_months': r'last\s+(\d+)\s+months?',
                'last_n_years': r'last\s+(\d+)\s+years?',
            }

            for pattern_name, pattern in time_patterns.items():
                match = re.search(pattern, prompt_lower)
                if match:
                    time_context[pattern_name] = int(match.group(1))
                    logger.info(f"🕒 Detected numbered time: {pattern_name}: {match.group(1)}")
                    break

            # Extract specific time periods (written numbers) - only if no numeric match
            if not any(
                    key.startswith('last_n_') or key.startswith('current_') or key in ['last_7_days', 'last_week'] for
                    key in time_context.keys()):
                time_patterns_words = {
                    'last_n_days': r'last\s+([a-z]+)\s+days?',
                    'last_n_weeks': r'last\s+([a-z]+)\s+weeks?',
                    'last_n_months': r'last\s+([a-z]+)\s+months?',
                    'last_n_hours': r'last\s+([a-z]+)\s+hours?'
                }
                for pattern_name, pattern in time_patterns_words.items():
                    match = re.search(pattern, prompt_lower)
                    if match:
                        word = match.group(1)
                        if word in number_words:
                            time_context[pattern_name] = number_words[word]
                            logger.info(f"🕒 Detected word-based time: {pattern_name}: {word} -> {number_words[word]}")
                            break

        return time_context

    @classmethod
    def detect_query_intent(cls, prompt: str) -> List[str]:
        """Detect query intent based on keywords"""
        prompt_lower = prompt.lower()
        detected_intents = []

        for intent, keywords in cls.INTENT_KEYWORDS.items():
            if any(keyword in prompt_lower for keyword in keywords):
                detected_intents.append(intent)

        # Explicitly detect count-like queries
        count_patterns = [r'how many', r'count of', r'number of', r'total']
        if any(re.search(pattern, prompt_lower) for pattern in count_patterns):
            if 'count' not in detected_intents:
                detected_intents.append('count')

        return detected_intents

    @classmethod
    def analyze_prompt(cls, prompt: str) -> Dict[str, Any]:
        """Comprehensive prompt analysis"""
        intents = cls.detect_query_intent(prompt)
        return {
            'collection': cls.get_collection_from_prompt(prompt),
            'time_context': cls.detect_time_context(prompt),
            'intents': intents,
            'needs_aggregation': any(intent in intents for intent in ['aggregation', 'insights', 'charts']),
            'needs_time_filter': bool(cls.detect_time_context(prompt)),
            'is_search_query': 'search' in intents,
            'is_count_query': 'count' in intents
        }


class QueryBuilder:
    """Builds MongoDB queries based on analysis"""

    @staticmethod
    def get_utc_offset_hours(user_timezone: str) -> float:
        """Get UTC offset in hours for the user's timezone"""
        try:
            import pytz
            from datetime import datetime

            user_tz = pytz.timezone(user_timezone)
            now = datetime.now(user_tz)
            utc_offset = now.utcoffset()
            return utc_offset.total_seconds() / 3600
        except Exception as e:
            logger.warning(f"Could not determine timezone offset for {user_timezone}: {e}")
            return 5.5  # Default to IST (+5:30) instead of UTC for your use case

    @staticmethod
    def build_time_filter(time_context: Dict[str, Any], user_timezone: str = "UTC") -> Optional[Dict[str, Any]]:
        """Build time-based filters with corrected logic"""
        if not time_context:
            return None

        # Get user's timezone offset
        utc_offset_hours = QueryBuilder.get_utc_offset_hours(user_timezone)

        # Use timezone-aware current time for all date calculations
        try:
            import pytz
            user_tz = pytz.timezone(user_timezone)
            now_local= datetime.datetime.now(user_tz)
        except Exception:
            now_local = datetime.datetime.now()

            # Direct day match - "today" in user timezone = today UTC adjusted
        # Direct day match - "today" in user timezone
        if time_context.get('today'):
            try:
                import pytz
                user_tz = pytz.timezone(user_timezone)

                # Get current time in user's timezone
                now_user_tz = datetime.datetime.now(user_tz)

                # Start of today in user's timezone (00:00:00)
                today_start_user = now_user_tz.replace(hour=0, minute=0, second=0, microsecond=0)

                # End of today in user's timezone (23:59:59.999)
                today_end_user = today_start_user + datetime.timedelta(days=1) - datetime.timedelta(microseconds=1)

                # Convert to UTC for database query
                today_start_utc = today_start_user.astimezone(pytz.UTC)
                today_end_utc = today_end_user.astimezone(pytz.UTC)

                return {
                    'timestamp.milliseconds': {
                        '$gte': int(today_start_utc.timestamp() * 1000),
                        '$lt': int(today_end_utc.timestamp() * 1000)
                    }
                }
            except Exception as e:
                logger.error(f"Timezone conversion failed: {e}")
                # Fallback to simple date string matching
                today_date = datetime.datetime.now().strftime('%Y%m%d')
                return {'timestamp.yearMonthDay': today_date}

        if time_context.get('yesterday'):
            try:
                import pytz
                user_tz = pytz.timezone(user_timezone)

                # Get current time in user's timezone
                now_user_tz = datetime.datetime.now(user_tz)

                # Start of yesterday in user's timezone (yesterday 00:00:00)
                yesterday_start_user = (now_user_tz - datetime.timedelta(days=1)).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )

                # End of yesterday in user's timezone (yesterday 23:59:59.999)
                yesterday_end_user = yesterday_start_user + datetime.timedelta(days=1) - datetime.timedelta(
                    microseconds=1)

                # Convert to UTC for database query
                yesterday_start_utc = yesterday_start_user.astimezone(pytz.UTC)
                yesterday_end_utc = yesterday_end_user.astimezone(pytz.UTC)

                return {
                    'timestamp.milliseconds': {
                        '$gte': int(yesterday_start_utc.timestamp() * 1000),
                        '$lt': int(yesterday_end_utc.timestamp() * 1000)
                    }
                }
            except Exception as e:
                logger.error(f"Timezone conversion failed for yesterday: {e}")
                # Fallback to simple date string matching
                yesterday_date = (datetime.datetime.now() - datetime.timedelta(days=1)).strftime('%Y%m%d')
                return {'timestamp.yearMonthDay': yesterday_date}

        now = datetime.datetime.now()

        # FIXED: Last 7 days (including today for consistency)
        if time_context.get('last_7_days'):
            try:
                import pytz
                user_tz = pytz.timezone(user_timezone)
                now_user_tz = datetime.datetime.now(user_tz)

                date_list = [
                    (now_user_tz - datetime.timedelta(days=i)).strftime('%Y%m%d')
                    for i in range(0, 7)  # 0 to 6 days ago (7 days total, including today)
                ]
                return {'timestamp.yearMonthDay': {'$in': date_list}}
            except Exception:
                # Fallback to system time
                date_list = [
                    (datetime.datetime.now() - datetime.timedelta(days=i)).strftime('%Y%m%d')
                    for i in range(0, 7)
                ]
                return {'timestamp.yearMonthDay': {'$in': date_list}}

        # FIXED: Last week (previous Monday to Sunday)
        if time_context.get('last_week'):
            # Get start of current week (Monday)
            days_since_monday = now.weekday()
            start_of_current_week = now - datetime.timedelta(days=days_since_monday)
            # Go back one more week to get previous week's Monday
            start_of_last_week = start_of_current_week - datetime.timedelta(days=7)

            date_list = [
                (start_of_last_week + datetime.timedelta(days=i)).strftime('%Y%m%d')
                for i in range(7)  # Monday to Sunday of previous week
            ]
            return {'timestamp.yearMonthDay': {'$in': date_list}}

        # FIXED: Current calendar month
        if time_context.get('current_month'):
            try:
                import pytz
                user_tz = pytz.timezone(user_timezone)
                now_user_tz = datetime.datetime.now(user_tz)
                year = now_user_tz.year
                month = now_user_tz.month
            except Exception:
                year = now.year
                month = now.month

            # Get the last day of current month
            if month == 12:
                last_day = 31
            else:
                last_day = (datetime.datetime(year, month + 1, 1) - datetime.timedelta(days=1)).day

            date_list = [
                datetime.datetime(year, month, day).strftime('%Y%m%d')
                for day in range(1, last_day + 1)
            ]
            return {'timestamp.yearMonthDay': {'$in': date_list}}

        # Current calendar week (Monday to Sunday)
        if time_context.get('current_week'):
            # Get start of week (Monday)
            days_since_monday = now.weekday()
            start_of_week = now - datetime.timedelta(days=days_since_monday)

            date_list = [
                (start_of_week + datetime.timedelta(days=i)).strftime('%Y%m%d')
                for i in range(7)
            ]
            return {'timestamp.yearMonthDay': {'$in': date_list}}

        # FIXED: Last N months (actual calendar months)
        if 'last_n_months' in time_context:
            try:
                import pytz
                user_tz = pytz.timezone(user_timezone)
                now_user_tz = datetime.datetime.now(user_tz)
            except Exception:
                now_user_tz = datetime.datetime.now()

            months_back = time_context['last_n_months']
            date_list = []

            for month_offset in range(months_back):
                # Calculate the target month/year
                target_month = now_user_tz.month - month_offset - 1
                target_year = now_user_tz.year

                while target_month <= 0:
                    target_month += 12
                    target_year -= 1

                # Get all days in that month
                if target_month == 12:
                    last_day = 31
                else:
                    last_day = (datetime.datetime(target_year, target_month + 1, 1) - datetime.timedelta(days=1)).day

                month_dates = [
                    datetime.datetime(target_year, target_month, day).strftime('%Y%m%d')
                    for day in range(1, last_day + 1)
                ]
                date_list.extend(month_dates)

            return {'timestamp.yearMonthDay': {'$in': date_list}}

        # CRITICAL FIX: Helper function now includes today by default for "last N days" queries
        def date_range_in_days(num_days: int, include_today: bool = True) -> Dict[str, Any]:
            """Generate date range for last N days"""
            try:
                import pytz
                user_tz = pytz.timezone(user_timezone)
                now_user_tz = datetime.datetime.now(user_tz)
            except Exception:
                now_user_tz = datetime.datetime.now()

            start_offset = 0 if include_today else 1
            date_list = [
                (now_user_tz - datetime.timedelta(days=i)).strftime('%Y%m%d')
                for i in range(start_offset, num_days + start_offset)
            ]
            return {'timestamp.yearMonthDay': {'$in': date_list}}

        # FIXED: Days/weeks/years with proper calculations - NOW INCLUDES TODAY
        if 'last_n_days' in time_context:
            # Include today by default for "last N days" queries to be user-friendly
            return date_range_in_days(time_context['last_n_days'], include_today=True)

        if 'last_n_weeks' in time_context:
            # For weeks, include current day for consistency
            return date_range_in_days(time_context['last_n_weeks'] * 7, include_today=True)

        if 'last_n_years' in time_context:
            # For years, include current day for consistency
            return date_range_in_days(time_context['last_n_years'] * 365, include_today=True)

        # Finer-grained: minutes/hours (use milliseconds timestamp)
        if 'last_n_minutes' in time_context:
            minutes_ago = now - datetime.timedelta(minutes=time_context['last_n_minutes'])
            return {'timestamp.milliseconds': {'$gte': int(minutes_ago.timestamp() * 1000)}}

        if 'last_n_hours' in time_context:
            hours_ago = now - datetime.timedelta(hours=time_context['last_n_hours'])
            return {'timestamp.milliseconds': {'$gte': int(hours_ago.timestamp() * 1000)}}

        return None

    # Updated build_content_filter method
    @staticmethod
    def build_content_filter(prompt: str, collection: str, machine_id: Optional[str] = None) -> Dict[str, Any]:
        """Build content-based filters"""
        filters = {}
        prompt_lower = prompt.lower()

        # Add machine ID filter if provided
        if machine_id:
            filters['Origin.SN'] = machine_id
            logger.info(f"🤖 Added machine filter: Origin.SN = {machine_id}")

        # Detect sorting requirements for recent/current/last keywords
        recent_keywords = [
            'recent', 'latest', 'last', 'new', 'current', 'newest', 'most recent',
            'recently', 'just', 'fresh', 'up to date', 'updated', 'now'
        ]

        needs_recent_sort = any(keyword in prompt_lower for keyword in recent_keywords)
        if needs_recent_sort:
            filters['_needs_recent_sort'] = True
            logger.info("🕒 Detected recent/current keywords - will sort by timestamp descending")

        # Collection-specific filters
        if collection == 'order':
            # Use OpenAI to extract specific product names
            extracted_product = QueryBuilder._extract_product_name_with_ai(prompt)

            if extracted_product:
                filters['productLowerCase'] = {'$regex': f'^{re.escape(extracted_product)}$', '$options': 'i'}
                logger.info(f"🎯 Extracted product filter: '{extracted_product}' -> {filters['productLowerCase']}")

        elif collection == 'machine_status':
            # Status filters
            if 'offline' in prompt_lower:
                filters['status'] = 'OFFLINE'
            elif 'online' in prompt_lower:
                filters['status'] = 'ONLINE'
            elif 'waiting' in prompt_lower:
                filters['status'] = 'WAITING'

        elif collection == 'error':
            # Enhanced error-specific filters
            error_extracted = False

            # Define specific error type patterns with their database values
            error_type_patterns = {
                # Pump errors
                r'drain pump error': 'drain pump error',
                r'drain pump': 'drain pump error',
                r'pump error': ['drain pump error', 'pump error'],  # Multiple possible matches

                # Interface errors
                r'external userinterface error': 'external userinterface error',
                r'userinterface error': 'external userinterface error',
                r'interface error': 'external userinterface error',
                r'ui error': 'external userinterface error',

                # Piston errors
                r'bottom piston': 'bottom piston error',
                r'top piston': 'top piston error',
                r'piston slide': 'piston slide error',
                r'piston error': ['bottom piston error', 'top piston error', 'top piston slide error'],
                r'piston': ['bottom piston error', 'top piston error', 'piston slide error'],

                # Temperature errors
                r'brewer temp': 'brewer temp',
                r'temperature': ['brewer temp', 'temperature'],
                r'temp': ['brewer temp', 'temperature'],
                r'sensor': ['temperature', 'sensor'],
                r'out of range': 'out of range',
                r'temperature range': 'temperature range',

                # System errors
                r'boot error': 'boot error',
                r'boot': 'boot error',
                r'system error': 'system error',
                r'file system': 'file system',
                r'journal': 'journal',
                r'sd card': 'sd card',
                r'format': 'format',

                # Water system errors
                r'water missing': 'water missing',
                r'water flow': 'water flow error',
                r'flow': 'water flow',
                r'drainage': 'drainage',

                # Door errors
                r'door': 'door',

                # Brewer errors
                r'brewer group': 'brewer group',
                r'missing group': 'missing group',
                r'brewer': 'brewer',
                r'group': 'group',

                # Hardware errors
                r'hardware': 'hardware',
                r'mechanical': 'mechanical',
                r'electrical': 'electrical'
            }

            # Try to match specific error types
            for pattern, db_values in error_type_patterns.items():
                if re.search(pattern, prompt_lower):
                    if isinstance(db_values, list):
                        # Multiple possible error types - use $in operator
                        filters['errorLowerCase'] = {'$in': db_values}
                        logger.info(f"🎯 Extracted multiple error types: {db_values}")
                    else:
                        # Single error type - exact match
                        filters['errorLowerCase'] = db_values
                        logger.info(f"🎯 Extracted specific error type: '{db_values}'")
                    error_extracted = True
                    break

            # Fallback: if no specific error type found, handle generic error filtering
            # if not error_extracted:
            #     if 'no error' in prompt_lower:
            #         filters['errorLowerCase'] = 'no error'
            #         logger.info("🎯 Filtering for 'no error' entries")
            #     elif any(word in prompt_lower for word in ['error', 'fault', 'issue', 'problem', 'trouble']):
            #         # Exclude 'no error' entries when looking for errors
            #         filters['errorLowerCase'] = {'$ne': 'no error'}
            #         logger.info("🎯 Filtering out 'no error' entries")

            # Handle error severity if mentioned
            severity_patterns = {
                r'critical': 'critical',
                r'warning': 'warning',
                r'alert': 'alert',
                r'failure': 'failure',
                r'major': 'major',
                r'minor': 'minor'
            }

            for pattern, severity in severity_patterns.items():
                if re.search(pattern, prompt_lower):
                    # Note: This assumes there's a severity field in your error documents
                    # If not, you might need to infer severity from error types
                    filters['severity'] = severity
                    logger.info(f"🎯 Added severity filter: {severity}")
                    break

            # Handle error code extraction if mentioned
            code_match = re.search(r'code\s+(\d+)', prompt_lower)
            if code_match:
                error_code = int(code_match.group(1))
                filters['code'] = error_code
                logger.info(f"🎯 Added error code filter: {error_code}")

        elif collection == 'state':
            # State-specific filters with exact database values
            state_extracted = False

            state_patterns = {
                # Most specific patterns first to avoid generic matches

                # Inactivity states (highest priority)
                r'device inactivity': ['The specified device has disconnected from us.',
                                       'iOS device actively disconnected'],
                r'inactivity occurred': ['The specified device has disconnected from us.',
                                         'iOS device actively disconnected'],
                r'inactivity': ['The specified device has disconnected from us.', 'iOS device actively disconnected'],
                r'inactive': ['The specified device has disconnected from us.', 'iOS device actively disconnected'],
                r'not active': ['The specified device has disconnected from us.', 'iOS device actively disconnected'],

                # Specific connection states
                r'device connected': 'Device Connected',
                r'ios device.*disconnected': 'iOS device actively disconnected',
                r'ios disconnected': 'iOS device actively disconnected',
                r'actively disconnected': 'iOS device actively disconnected',
                r'device has disconnected': 'The specified device has disconnected from us.',
                r'device disconnected': 'The specified device has disconnected from us.',
                r'connection has timed out': 'The connection has timed out unexpectedly.',
                r'timed out': 'The connection has timed out unexpectedly.',
                r'timeout': 'The connection has timed out unexpectedly.',
                r'slave module missing': 'Slave module missing',
                r'module missing': 'Slave module missing',

                # Bean hopper states - exact matches
                r'bean hopper 1 empty': 'Bean hopper 1 empty',
                r'hopper 1 empty': 'Bean hopper 1 empty',
                r'bean hopper 2 empty': 'Bean hopper 2 empty',
                r'hopper 2 empty': 'Bean hopper 2 empty',
                r'beans missing': 'Beans missing',
                r'missing beans': 'Beans missing',

                # Door states
                r'door open': 'Door open',
                r'open door': 'Door open',

                # Waste management - exact matches
                r'dreg bin full': 'Dreg bin full',
                r'bin full': 'Dreg bin full',
                r'dreg bin missing': 'Dreg bin missing',
                r'bin missing': 'Dreg bin missing',
                r'waste tray missing': 'Waste tray missing',
                r'tray missing': 'Waste tray missing',

                # Cleaning states
                r'needs cleaning error': 'Needs Cleaning error',
                r'needs cleaning': 'Needs Cleaning error',
                r'cleaning error': 'Needs Cleaning error',
                r'maintenance required': 'Needs Cleaning error',  # Map to closest match

                # Error states
                r'unknown error': 'Unknown error.',
                r'unknown': 'Unknown error.',

                # Generic patterns (lower priority - only match if more specific ones don't)
                r'empty hopper': ['Bean hopper 1 empty', 'Bean hopper 2 empty'],
                r'hopper empty': ['Bean hopper 1 empty', 'Bean hopper 2 empty'],
                r'bean hopper': ['Bean hopper 1 empty', 'Bean hopper 2 empty', 'Beans missing'],
                r'hopper': ['Bean hopper 1 empty', 'Bean hopper 2 empty'],
                r'bean': ['Bean hopper 1 empty', 'Bean hopper 2 empty', 'Beans missing'],
                r'door': 'Door open',
                r'dreg bin': ['Dreg bin full', 'Dreg bin missing'],
                r'dreg': ['Dreg bin full', 'Dreg bin missing'],
                r'bin': ['Dreg bin full', 'Dreg bin missing'],
                r'waste tray': 'Waste tray missing',
                r'waste': 'Waste tray missing',
                r'full': 'Dreg bin full',
                r'missing': ['Dreg bin missing', 'Waste tray missing', 'Beans missing', 'Slave module missing'],
                r'clean': ['CLEAN', 'Clean'],  # Both variants exist
                r'cleaning': ['CLEAN', 'Clean', 'Needs Cleaning error'],
                r'connected': 'Device Connected',
                r'disconnected': ['The specified device has disconnected from us.', 'iOS device actively disconnected'],
                r'module': 'Slave module missing',
                r'device connection': ['Device Connected', 'The specified device has disconnected from us.',
                                       'iOS device actively disconnected'],
                r'error': ['Needs Cleaning error', 'Unknown error.']
            }

            # Try to match specific state patterns
            for pattern, db_values in state_patterns.items():
                if re.search(pattern, prompt_lower):
                    if isinstance(db_values, list):
                        # Multiple possible states - use $in operator
                        filters['m'] = {'$in': db_values}
                        logger.info(f"🎯 Extracted multiple state types: {db_values}")
                    else:
                        # Single state - exact match
                        filters['m'] = db_values
                        logger.info(f"🎯 Extracted specific state: '{db_values}'")
                    state_extracted = True
                    break

            # Fallback for generic state queries if no specific pattern matched
            if not state_extracted:
                # Check for general state-related keywords
                general_state_keywords = ['status', 'condition', 'health', 'operational', 'maintenance']
                if any(keyword in prompt_lower for keyword in general_state_keywords):
                    # Don't add specific filters, let it return all states
                    logger.info("🎯 General state query - no specific filter applied")
                else:
                    # If state collection is selected but no specific state detected,
                    # exclude common non-error states for more relevant results
                    # common_ok_states = ['Device Connected', 'CLEAN', 'Clean']
                    # filters['m'] = {'$nin': common_ok_states}
                    logger.info("🎯 State query with no specific pattern - excluding common OK states")

        return filters

    @staticmethod
    def _extract_product_name_with_ai(prompt: str) -> Optional[str]:
        """Extract product name using OpenAI with context awareness"""
        try:
            system_prompt = """You are a product name extractor for a coffee machine system. Extract ONLY the specific drink/product name from user queries.

                                Rules:
                                - Return ONLY the exact product name (e.g., "Flat White", "Sparkling Water", "Apple / Rhubarb")
                                - Return "NONE" if the query asks for general information (e.g., "show all drinks", "recent orders")
                                - Return "NONE" for questions without specific products (e.g., "what drinks", "which products")
                                - Handle multi-word names correctly (e.g., "HOT WATER热水", "Ambient Water 16oz")
                                - Preserve exact spelling and casing from the query
                                - Return "NONE" for machine-only queries (e.g., "machine 123 status")

                                Examples:
                                - "how many Flat White were ordered" → "Flat White"
                                - "count of Sparkling Water today" → "Sparkling Water" 
                                - "show me recent orders" → "NONE"
                                - "what drinks were popular" → "NONE"
                                - "Apple / Rhubarb sales" → "Apple / Rhubarb"
                                - "machine 123 made PICCOLO" → "PICCOLO"
                                - "HOT WATER热水 count" → "HOT WATER热水"
                                """

            response = openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Extract product name from: {prompt}"}
                ],
                temperature=0.1,
                max_tokens=50
            )

            result = response.choices[0].message.content.strip()
            return None if result == "NONE" else result

        except Exception as e:
            logger.error(f"OpenAI extraction failed: {e}")
            return None

    # Updated build_aggregation_pipeline method
    @staticmethod
    def build_aggregation_pipeline(analysis: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build aggregation pipeline based on analysis with sorting support"""
        pipeline = []
        collection = analysis['collection']
        intents = analysis['intents']

        # Check if recent sorting is needed
        needs_recent_sort = filters.pop('_needs_recent_sort', False)

        # Add match stage for filters (after removing the sort flag)
        if filters:
            pipeline.append({"$match": filters})

        # Add sorting stage if recent keywords were detected
        if needs_recent_sort:
            # Sort by timestamp in descending order (most recent first)
            sort_stage = {"$sort": {"timestamp.milliseconds": -1}}
            pipeline.append(sort_stage)
            logger.info("🔄 Added descending timestamp sort for recent results")

        # Collection-specific aggregation logic
        if collection == 'order':
            if 'aggregation' in intents:
                pipeline.extend([
                    {
                        "$group": {
                            "_id": "$productLowerCase",
                            "count": {"$sum": 1},
                            "latest_timestamp": {"$max": "$timestamp.milliseconds"}  # Keep latest timestamp for sorting
                        }
                    },
                    {"$sort": {"latest_timestamp": -1} if needs_recent_sort else {"count": -1}},
                    {
                        "$project": {
                            "drink": "$_id",
                            "orders": "$count",
                            "latest_order": "$latest_timestamp",
                            "_id": 0
                        }
                    }
                ])

        elif collection == 'machine_status':
            if 'aggregation' in intents:
                pipeline.extend([
                    {
                        "$group": {
                            "_id": "$status",
                            "count": {"$sum": 1},
                            "latest_timestamp": {"$max": "$timestamp.milliseconds"}
                        }
                    },
                    {"$sort": {"latest_timestamp": -1} if needs_recent_sort else {"count": -1}}
                ])

        elif collection == 'error':
            if 'aggregation' in intents or True:  # Always allow aggregation for error
                group_stage = {
                    "$group": {
                        "_id": "$errorLowerCase",
                        "count": {"$sum": 1},
                        "machines": {"$addToSet": "$Origin.SN"},
                        "latest_timestamp": {"$max": "$timestamp.milliseconds"},
                        "error_codes": {"$addToSet": "$code"}
                    }
                }
                pipeline.append(group_stage)

                # Sort by latest timestamp if recent sort needed, otherwise by count
                sort_stage = {"$sort": {"latest_timestamp": -1} if needs_recent_sort else {"count": -1}}
                pipeline.append(sort_stage)

                pipeline.append({
                    "$project": {
                        "error": "$_id",
                        "count": "$count",
                        "machines": "$machines",
                        "latest_occurrence": "$latest_timestamp",
                        "error_codes": "$error_codes",
                        "_id": 0
                    }
                })

        elif collection == 'state':
            if 'aggregation' in intents:
                pipeline.extend([
                    {
                        "$group": {
                            "_id": "$m",
                            "count": {"$sum": 1},
                            "latest_timestamp": {"$max": "$timestamp.milliseconds"}
                        }
                    },
                    {"$sort": {"latest_timestamp": -1} if needs_recent_sort else {"count": -1}}
                ])

        # If no aggregation but recent sort is needed, add limit to prevent too many results
        if needs_recent_sort and not any('$group' in stage for stage in pipeline):
            pipeline.append({"$limit": 50})  # Limit recent results to 50 documents
            logger.info("🔢 Added limit of 50 for recent non-aggregated results")

        return pipeline


class MongoDBMCPClient:
    """Enhanced MongoDB MCP client with better query handling"""

    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self.process = None
        self.is_connected = False
        self.request_id = 0
        self.available_tools = []
        self.response_buffer = b""

    async def start(self):
        """Start MongoDB MCP server"""
        try:
            cmd_args = [
                "npx", "-y", "mongodb-mcp-server",
                "--connectionString", self.connection_string,
                "--readOnly"
            ]

            self.process = await asyncio.create_subprocess_exec(
                *cmd_args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            # Test connection
            tools_result = await self.send_mcp_request("tools/list", {})
            if "error" not in tools_result and "tools" in tools_result:
                self.available_tools = [tool["name"] for tool in tools_result["tools"]]
                self.is_connected = True
                logger.info(f"✅ MCP connected. Tools: {self.available_tools}")
                return True
            return False

        except Exception as e:
            logger.error(f"❌ MCP failed: {e}")
            return False

    async def read_json_response(self, timeout: float = 60.0) -> Optional[Dict[str, Any]]:
        """Read and parse JSON-RPC response with proper buffering"""
        start_time = time.time()

        while time.time() - start_time < timeout:
            try:
                # Read available data
                data = await asyncio.wait_for(
                    self.process.stdout.read(8192), timeout=1.0
                )

                if not data:
                    break

                self.response_buffer += data

                # Try to find complete JSON messages
                while b'\n' in self.response_buffer:
                    line, self.response_buffer = self.response_buffer.split(b'\n', 1)

                    if not line.strip():
                        continue

                    try:
                        response = json.loads(line.decode('utf-8'))

                        # Skip notifications (method calls from server)
                        if "method" in response:
                            continue

                        # Return the response if it has an ID
                        if "id" in response:
                            return response

                    except json.JSONDecodeError as e:
                        logger.warning(f"JSON decode error: {e}, data: {line[:100]}")
                        continue

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error reading response: {e}")
                break

        return None

    async def ensure_connection(self):
        """Ensure MCP connection is healthy, reconnect if needed - NO RECURSION"""
        if not self.process or self.process.returncode is not None:
            logger.warning("Process died, attempting reconnection...")
            return await self.start()

        # Test connection with a direct health check - DON'T use send_mcp_request here
        try:
            # Simple direct test without going through send_mcp_request
            if self.process.stdin.is_closing():
                logger.warning("stdin closed, reconnecting...")
                return await self.start()

            # The process exists and stdin is open - assume healthy for now
            return self.is_connected

        except Exception as e:
            logger.warning(f"Connection check failed: {e}, reconnecting...")
            return await self.start()

    async def send_mcp_request(self, method: str, params: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
        """Send JSON-RPC request to MCP with simple reconnection"""

        # Simple check - don't call ensure_connection to avoid recursion
        if not self.process or self.process.returncode is not None:
            logger.warning("No process, attempting restart...")
            if not await self.start():
                return {"error": "Could not start MCP process"}

        try:
            self.request_id += 1
            request = {
                "jsonrpc": "2.0",
                "id": self.request_id,
                "method": method,
                "params": params
            }

            request_json = json.dumps(request) + "\n"

            if self.process.stdin.is_closing():
                return {"error": "MCP stdin closed"}

            self.process.stdin.write(request_json.encode())
            await self.process.stdin.drain()

            response = await self.read_json_response(timeout)

            if response is None:
                return {"error": f"Request timed out after {timeout}s"}

            if response.get("id") != self.request_id:
                return {"error": "Mismatched response ID"}

            if "result" in response:
                return response["result"]
            elif "error" in response:
                return {"error": response["error"]}
            else:
                return {"error": "Invalid response format"}

        except (BrokenPipeError, ConnectionResetError) as e:
            return {"error": f"Connection broken: {str(e)}"}
        except Exception as e:
            logger.error(f"MCP request error: {e}")
            return {"error": str(e)}

    async def execute_query(self, prompt: str, database: str, collection: Optional[str] = None,
                            machine_id: Optional[str] = None, user_timezone: str = "Asia/Kolkata") -> Dict[str, Any]:
        """Execute query based on prompt analysis with optional machine ID filter"""
        start_time = time.time()

        # Analyze the prompt
        analysis = QueryAnalyzer.analyze_prompt(prompt)
        if collection:
            analysis['collection'] = collection

        logger.info(f"Query analysis: {json.dumps(analysis, indent=2)}")

        # Build filters with machine ID support
        # Build filters with timezone conversion
        time_filter = QueryBuilder.build_time_filter(analysis['time_context'], user_timezone)
        content_filter = QueryBuilder.build_content_filter(prompt, analysis['collection'], machine_id)

        # Combine filters
        combined_filters = {}
        if time_filter:
            combined_filters.update(time_filter)
        if content_filter:
            combined_filters.update(content_filter)

        logger.info(f"Combined filters: {json.dumps(combined_filters, indent=2)}")

        # Detect various query intentions
        prompt_lower = prompt.lower()

        # Count-related keywords
        count_keywords = ['count', 'how many', 'number of', 'total', 'quantity of', 'amount of']
        has_count_keywords = any(kw in prompt_lower for kw in count_keywords)

        # Popularity/aggregation keywords
        popularity_keywords = ['popular', 'top', 'most', 'best', 'favorite', 'highest', 'lowest', 'maximum', 'minimum']
        is_popularity_query = any(word in prompt_lower for word in popularity_keywords)

        # Full list/details keywords
        list_keywords = ['list', 'show', 'get all', 'display', 'details', 'all orders', 'all the', 'everything',
                         'show me all', 'show me']
        wants_full_list = any(keyword in prompt_lower for keyword in list_keywords)

        result = None
        tool_used = None

        # Strategy 1: Handle distinct queries
        if 'distinct' in prompt_lower:
            logger.info("Trying distinct query...")
            distinct_field = {
                'order': 'productLowerCase',
                'error': 'errorLowerCase',
                'machine_status': 'status',
                'state': 'm'
            }.get(analysis['collection'])

            if distinct_field and 'distinct' in getattr(self, 'available_tools', []):
                result = await self.send_mcp_request("tools/call", {
                    "name": "distinct",
                    "arguments": {
                        "database": database,
                        "collection": analysis['collection'],
                        "field": distinct_field,
                        "query": combined_filters
                    }
                }, timeout=60.0)
                tool_used = "distinct"

        # Strategy 2: Force aggregation for popularity queries
        elif is_popularity_query:
            logger.info("Forcing aggregation for popularity analysis...")
            pipeline = QueryBuilder.build_aggregation_pipeline(analysis, combined_filters)
            result = await self.send_mcp_request("tools/call", {
                "name": "aggregate",
                "arguments": {
                    "database": database,
                    "collection": analysis['collection'],
                    "pipeline": pipeline
                }
            }, timeout=180.0)
            tool_used = "aggregate (popularity)"

        # CRITICAL FIX: Use aggregation for ALL queries, then let OpenAI format the response
        # This ensures consistent data access regardless of query phrasing
        elif wants_full_list or has_count_keywords or analysis['needs_aggregation']:
            logger.info("Using aggregation for consistent results...")
            pipeline = QueryBuilder.build_aggregation_pipeline(analysis, combined_filters)

            # For count queries, we still use aggregation but may add a count stage
            if has_count_keywords and not wants_full_list:
                # For pure count queries, we can add a count stage at the end
                # But first, let's get the aggregated data and let OpenAI format it
                logger.info("Count query detected - using aggregation with count formatting")

            # Don't add arbitrary limits for any queries - let the data flow through
            # Remove any existing limits from the pipeline for consistency
            pipeline = [stage for stage in pipeline if '$limit' not in stage]
            logger.info("Removed arbitrary limits for consistent results")

            result = await self.send_mcp_request("tools/call", {
                "name": "aggregate",
                "arguments": {
                    "database": database,
                    "collection": analysis['collection'],
                    "pipeline": pipeline
                }
            }, timeout=180.0)
            tool_used = "aggregate (unified)"

        # Strategy 3: Default fallback - ALWAYS USE AGGREGATION
        if result is None or "error" in result:
            logger.info("Using default aggregation fallback...")
            combined_filters_clean = combined_filters.copy()
            combined_filters_clean.pop('_needs_recent_sort', None)

            pipeline = []
            if combined_filters_clean:
                pipeline.append({"$match": combined_filters_clean})

            # Add reasonable safety limit only for the default fallback
            pipeline.append({"$limit": 20})
            logger.info(f"Applied safety limit for fallback")

            result = await self.send_mcp_request("tools/call", {
                "name": "aggregate",
                "arguments": {
                    "database": database,
                    "collection": analysis['collection'],
                    "pipeline": pipeline
                }
            }, timeout=180.0)
            tool_used = "aggregate (default)"

        execution_time = time.time() - start_time
        logger.info(f"Query completed with {tool_used}, execution time: {execution_time:.2f}s")

        return {
            "result": result,
            "analysis": analysis,
            "filters": combined_filters,
            "tool_used": tool_used,
            "execution_time": execution_time,
            "machine_id": machine_id
        }

    async def stop(self):
        """Stop MCP server"""
        if self.process:
            self.process.terminate()
            await self.process.wait()


def create_user_response(user_query: str, response_data: Any, analysis: Dict[str, Any],
                         machine_id: Optional[str] = None) -> str:
    """Create user-friendly response using OpenAI"""
    try:
        # Log the raw JSON prettily for debugging
        # logger.info("Raw MCP JSON response:\n%s", json.dumps(response_data, indent=2))
        # Count how many documents were returned
        if isinstance(response_data, list):
            document_count = len(response_data)
        elif isinstance(response_data, dict) and "content" in response_data:
            # If wrapped in a structure like your log (list of dicts with text)
            document_count = sum(1 for c in response_data["content"] if "text" in c and c["text"].startswith("{"))
        else:
            document_count = 1

        logger.info("Raw MCP JSON response documents: %s", document_count)

        # # Log the raw JSON prettily for debugging
        # logger.info("Raw MCP JSON response:\n%s", json.dumps(response_data, indent=2))
        # Create context-aware system prompt
        machine_context = f" for machine {machine_id}" if machine_id else ""
        system_prompt = f"""You are a helpful assistant for a coffee machine analytics system. Your job is to create user-friendly responses from database query results{machine_context}.

Guidelines:
- Create well-formatted, easy-to-read responses
- Use tables, lists, or structured formats when appropriate
- Don't mention technical details like collection names or MongoDB operations
- Focus on the business insights and actionable information
- If the data shows trends or patterns, highlight them
- Use natural language and avoid technical jargon
- Don't mention color codes or technical field names
- Make the response conversational and informative
- If the user's query contains a product or drink name that does not exist in the database, do not try to guess or correct it. Clearly state that there are zero results for the exact product name the user provided.
- Do not reinterpret or auto-correct misspelled product names.
{"- When responding about a specific machine, always mention the machine ID in your response." if machine_id else ""}

The user asked about: {user_query}

Convert the following database response into a user-friendly answer:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",
             "content": f"User Query: {user_query}\n\nDatabase Response: {json.dumps(response_data, indent=2)}"}
        ]

        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0.3,
            max_tokens=1000
        )

        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"OpenAI response generation failed: {e}")
        # Fallback to simple JSON formatting
        machine_info = f" for machine {machine_id}" if machine_id else ""
        return f"Here's what I found{machine_info}:\n\n```json\n{json.dumps(response_data, indent=2)}\n```"


# Global client
mcp_client: Optional[MongoDBMCPClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mcp_client

    connection_string = os.getenv("MONGODB_CONNECTION_STRING")
    if not connection_string:
        raise RuntimeError("MONGODB_CONNECTION_STRING required")

    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        logger.warning("⚠️  OPENAI_API_KEY not found - responses will be in raw JSON format")

    mcp_client = MongoDBMCPClient(connection_string)

    if not await mcp_client.start():
        raise RuntimeError("MCP connection failed")

    yield

    if mcp_client:
        await mcp_client.stop()


app = FastAPI(title="Enhanced MongoDB MCP Backend", lifespan=lifespan)

# Security scheme
security = HTTPBearer()


# API Key validation
async def validate_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """
    Validate API key from Authorization header
    Expected format: Authorization: Bearer YOUR_API_KEY
    """
    expected_api_key = os.getenv("API_KEY")

    if not expected_api_key:
        raise HTTPException(
            status_code=500,
            detail="Server configuration error: API_KEY not configured"
        )

    if credentials.credentials != expected_api_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return credentials.credentials


# Optional: Create a dependency that can be used to protect specific routes
def require_api_key():
    return Depends(validate_api_key)


@app.get("/")
async def root(api_key: str = require_api_key()):
    return {
        "message": "Enhanced MongoDB MCP Backend with OpenAI Integration",
        "supported_collections": ["order", "state", "machine_status", "error"],
        "features": [
            "Advanced keyword-based collection detection",
            "Time-aware query processing",
            "Intent-based query optimization",
            "Smart aggregation pipeline building",
            "User-friendly responses via OpenAI",
            "Comprehensive error handling",
            "Improved JSON-RPC communication",
            "Multiple query strategies with fallbacks",
            "Machine-specific query support"
        ],
        "endpoints": [
            "POST /chat - General chat endpoint for all machines",
            "POST /query - General query endpoint for all machines",
            "POST /query/{machineId} - Machine-specific query endpoint",
            "GET /debug/{collection} - Debug collection structure",
            "GET /tools - Get available tools and system status"
        ],
        "examples": [
            "General queries: 'What is the most popular drink today?'",
            "Machine-specific: 'How many cappuccino did machine 15583765 make in last 7 days?'",
            "Error queries: 'Show me errors from machine 11400939 in the last 7 days'",
            "Status queries: 'Is the door open on machine 5702118?'",
            "Connectivity: 'Show me machine connectivity issues in the last 24 hours?'"
        ]
    }


@app.post("/chat")
async def chat_endpoint(request: dict, api_key: str = require_api_key()):
    """Main chat endpoint with enhanced query processing"""
    if not mcp_client or not mcp_client.is_connected:
        raise HTTPException(status_code=503, detail="MCP not connected")

    try:
        user_query = request.get('message', '')
        if not user_query:
            raise HTTPException(status_code=400, detail="Message is required")

        # Execute query with enhanced processing
        query_result = await mcp_client.execute_query(
            user_query,
            "coffeecloud_db1"
        )

        if "error" in query_result.get("result", {}):
            return {"response": f"Sorry, I encountered an error: {query_result['result']['error']}"}

        # Generate user-friendly response using OpenAI
        user_response = create_user_response(
            user_query,
            query_result["result"],
            query_result["analysis"]
        )

        return {
            "response": user_response,
            "execution_time": query_result["execution_time"]
        }

    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        return {"response": f"Sorry, I encountered an error: {str(e)}"}


# @app.post("/query", response_model=QueryResponse)
# async def query_endpoint(request: QueryRequest, api_key: str = require_api_key()):
#     """Enhanced query endpoint with comprehensive analysis"""
#     if not mcp_client or not mcp_client.is_connected:
#         raise HTTPException(status_code=503, detail="MCP not connected")

#     try:
#         # Execute query with enhanced processing
#         query_result = await mcp_client.execute_query(
#             request.prompt,
#             "coffeecloud_db1",
#             request.collection
#         )

#         if "error" in query_result.get("result", {}):
#             return QueryResponse(
#                 success=False,
#                 error=query_result["result"]["error"],
#                 execution_time=query_result["execution_time"]
#             )

#         # Generate user-friendly response using OpenAI
#         user_response = create_user_response(
#             request.prompt,
#             query_result["result"],
#             query_result["analysis"]
#         )

#         return QueryResponse(
#             success=True,
#             data=user_response,
#             execution_time=query_result["execution_time"]
#         )

#     except Exception as e:
#         return QueryResponse(
#             success=False,
#             error=str(e)
#         )


@app.post("/query/{machine_id}", response_model=QueryResponse)
async def machine_query_endpoint(
        machine_id: str = Path(..., description="Machine ID to filter queries"),
        request: MachineQueryRequest = None,
        api_key: str = require_api_key()
):
    """Machine-specific query endpoint with machine ID filter"""
    if not mcp_client or not mcp_client.is_connected:
        raise HTTPException(status_code=503, detail="MCP not connected")

    try:
        # Validate machine ID format (assuming it's numeric)
        if not machine_id.isdigit():
            raise HTTPException(status_code=400, detail="Machine ID must be numeric")

        # Execute query with machine ID filter
        query_result = await mcp_client.execute_query(
            request.prompt,
            "coffeecloud_db1",
            request.collection,
            machine_id
        )

        # Fix: Check if result exists and has error before checking content
        if not query_result or not query_result.get("result") or "error" in query_result.get("result", {}):
            error_msg = "Query execution failed"
            if query_result and query_result.get("result") and "error" in query_result["result"]:
                error_msg = query_result["result"]["error"]

            return QueryResponse(
                success=False,
                error=error_msg,
                execution_time=query_result.get("execution_time", 0) if query_result else 0
            )

        # Generate user-friendly response using OpenAI with machine context
        user_response = create_user_response(
            request.prompt,
            query_result["result"],
            query_result["analysis"],
            machine_id
        )

        return QueryResponse(
            success=True,
            data=user_response,
            execution_time=query_result["execution_time"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Machine query endpoint error: {e}")
        return QueryResponse(
            success=False,
            error=str(e)
        )


@app.get("/debug/{collection}")
async def debug_collection(collection: str, limit: int = 5, api_key: str = require_api_key()):
    """Debug endpoint to check collection structure and sample data"""
    if not mcp_client or not mcp_client.is_connected:
        raise HTTPException(status_code=503, detail="MCP not connected")

    try:
        # Get sample documents
        result = await mcp_client.send_mcp_request("tools/call", {
            "name": "find",
            "arguments": {
                "database": "coffeecloud_db1",
                "collection": collection,
                "query": {},
                "options": {"limit": limit}
            }
        }, timeout=60.0)

        # Get collection count
        count_result = await mcp_client.send_mcp_request("tools/call", {
            "name": "count",
            "arguments": {
                "database": "coffeecloud_db1",
                "collection": collection,
                "query": {}
            }
        }, timeout=60.0)

        # Log the debug results
        logger.info(f"🔍 Debug for {collection}: {json.dumps(result, indent=2)}")

        return {
            "collection": collection,
            "total_documents": count_result.get("content", [{}])[0].get("text",
                                                                        "unknown") if count_result else "unknown",
            "sample_documents": result.get("content", []),
            "query_time": "fast" if result else "failed"
        }

    except Exception as e:
        return {"error": str(e)}


@app.get("/tools")
async def get_available_tools(api_key: str = require_api_key()):
    """Get available MCP tools and system status"""
    if not mcp_client or not mcp_client.is_connected:
        raise HTTPException(status_code=503, detail="MCP not connected")

    return {
        "available_tools": mcp_client.available_tools,
        "connection_status": "connected" if mcp_client.is_connected else "disconnected",
        "openai_enabled": bool(os.getenv("OPENAI_API_KEY")),
        "supported_collections": ["order", "state", "machine_status", "error"],
        "endpoints": {
            "general_chat": "/chat",
            "general_query": "/query",
            "machine_specific_query": "/query/{machineId}",
            "debug": "/debug/{collection}",
            "tools": "/tools"
        }
    }


if __name__ == "__main__":
    print("🚀 Enhanced MongoDB MCP Backend with OpenAI Integration")
    print("📊 Advanced query analysis and processing")
    print("🔍 Supported collections: order, state, machine_status, error")
    print("🤖 Machine-specific query support added")
    print("⏱️  Improved timeout handling and JSON-RPC communication")

    connection_string = os.getenv("MONGODB_CONNECTION_STRING")
    if not connection_string:
        print("❌ MONGODB_CONNECTION_STRING required")
        exit(1)

    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        print("⚠️  OPENAI_API_KEY not found - responses will be in raw JSON format")
    else:
        print("✅ OpenAI integration enabled")

    print("✅ Starting server...")
    uvicorn.run(app, host="0.0.0.0", port=8010, log_level="info")