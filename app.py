import re
import html
import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="주말 영화 예매 실패 방지 예측기", page_icon="🎬", layout="wide")

# 커스텀 스타일 주입
st.markdown("""
<style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

    html, body, [class*="css"] {
        font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }

    /* 상단 히어로 배너 */
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #1e293b 55%, #312e81 100%);
        color: #f8fafc;
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.25);
        color: #c7d2fe;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        border: 1px solid rgba(165, 180, 252, 0.3);
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.5;
    }

    /* 섹션 카드 */
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .section-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.7rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* 요약 KPI 카드 */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.45rem;
    }

    /* 상태별 강조 카드 */
    .risk-high {
        border-top: 4px solid #ef4444;
        background: linear-gradient(180deg, #fef2f2 0%, #ffffff 42%);
    }
    .risk-mid {
        border-top: 4px solid #f59e0b;
        background: linear-gradient(180deg, #fffbeb 0%, #ffffff 42%);
    }
    .risk-low {
        border-top: 4px solid #10b981;
        background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 42%);
    }
    .risk-none {
        border-top: 4px solid #94a3b8;
        background: linear-gradient(180deg, #f8fafc 0%, #ffffff 42%);
    }

    /* 배지 / 태그 */
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.55rem;
    }
    .chip {
        display: inline-flex;
        align-items: center;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #e2e8f0;
    }
    .chip-red {
        background: #fee2e2;
        color: #b91c1c;
        border-color: #fecaca;
    }
    .chip-blue {
        background: #e0e7ff;
        color: #3730a3;
        border-color: #c7d2fe;
    }
    .chip-green {
        background: #dcfce7;
        color: #166534;
        border-color: #bbf7d0;
    }

    /* 커스텀 프로그레스 바 */
    .gauge-wrap {
        background: #e2e8f0;
        border-radius: 999px;
        height: 12px;
        width: 100%;
        overflow: hidden;
        margin: 0.6rem 0 0.85rem 0;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.35s ease;
    }

    /* 가이드 박스 */
    .guide-box {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-top: 0.6rem;
        border-left: 4px solid #6366f1;
        background: #f8fafc;
        color: #1e293b;
        font-size: 0.9rem;
        line-height: 1.6;
    }
    .guide-box.danger {
        border-left-color: #ef4444;
        background: #fef2f2;
    }
    .guide-box.warn {
        border-left-color: #f59e0b;
        background: #fffbeb;
    }
    .guide-box.safe {
        border-left-color: #10b981;
        background: #ecfdf5;
    }
    .guide-title {
        font-weight: 700;
        font-size: 0.96rem;
        margin-bottom: 0.35rem;
    }
</style>
""", unsafe_allow_html=True)

API_KEY = "560a557926752cca1b3021ec378174b4"

# 지점별 체감 규모 가중치 보정 (상권·규모 특성 반영)
THEATER_CAPACITY_OVERRIDES = {
    "메가박스 전대(광주)": 0.85,
    "CGV 광주용봉": 1.22,
    "메가박스 광주하남": 1.18,
    "롯데시네마 수완": 1.15,
    "CGV 광주충장로": 0.95,
    "롯데시네마 충장로": 0.92,
    "광주독립영화관": 0.75,
    "광주극장": 0.72,
    "국립아시아문화전당 극장3": 0.75,
}

MANUAL_OPEN_DATES = {
    "극장판 래브라도: 망고축제를 지켜라": "20261003",
    "파리스 그린이 밝는 날에": "20261014",
    "마틸다": "20261021",
    "발푸르기스의 회천": "20261104",
    "극장판 마법소녀 마도카☆마기카 <발푸르기스의 회천>": "20261104",
    "더 랍스터": "20261111",
    "뱅드림 프리마": "20261119",
    "프리마 오로라": "20261119",
    "뱅드림! 아베 무지카 프리마 오로라": "20261119",
    "영화 BanG Dream! Ave Mujica prima aurora": "20261119",
    "그로테스크": "20261126",
    "러브 와이파이 궁": "20261202",
    "마더 민: 붉은 마녀": "20261205",
    "아기상어 크리스마스 스페셜: 산타 선발 대회": "20261205",
}

EXCLUSIVE_CHAINS = {
    "극장판 래브라도: 망고축제를 지켜라": "CGV",
    "더 랍스터": "CGV",
    "러브 와이파이 궁": "CGV",
    "마더 민: 붉은 마녀": "CGV",
    "아기상어 크리스마스 스페셜: 산타 선발 대회": "CGV",
    "뱅드림 프리마": "메가박스",
    "프리마 오로라": "메가박스",
    "뱅드림! 아베 무지카 프리마 오로라": "메가박스",
    "영화 BanG Dream! Ave Mujica prima aurora": "메가박스",
    "그로테스크": "메가박스",
    "발푸르기스의 회천": "롯데시네마",
    "극장판 마법소녀 마도카☆마기카 <발푸르기스의 회천>": "롯데시네마",
    "파리스 그린이 밝는 날에": "롯데시네마",
    "마틸다": "롯데시네마",
    "보이는 여고생": "롯데시네마",
}

NO_SCREENING_THEATERS_BY_MOVIE = {
    "뱅드림 프리마": {
        "광주독립영화관",
        "광주극장",
        "국립아시아문화전당 극장3",
        "순천시네마",
        "여수작은영화관",
        "해남시네마",
        "고흥작은영화관",
    },
    "프리마 오로라": {
        "광주독립영화관",
        "광주극장",
        "국립아시아문화전당 극장3",
        "순천시네마",
        "여수작은영화관",
        "해남시네마",
        "고흥작은영화관",
    },
    "뱅드림! 아베 무지카 프리마 오로라": {
        "광주독립영화관",
        "광주극장",
        "국립아시아문화전당 극장3",
        "순천시네마",
        "여수작은영화관",
        "해남시네마",
        "고흥작은영화관",
    },
    "영화 BanG Dream! Ave Mujica prima aurora": {
        "광주독립영화관",
        "광주극장",
        "국립아시아문화전당 극장3",
        "순천시네마",
        "여수작은영화관",
        "해남시네마",
        "고흥작은영화관",
    },
    "발푸르기스의 회천": {
        "광주극장",
        "광주독립영화관",
    },
    "극장판 마법소녀 마도카☆마기카 <발푸르기스의 회천>": {
        "광주극장",
        "광주독립영화관",
    },
}

REGION_CODES = {
    "전남광주통합특별시 (광주+전남)": ["0105050", "0105130"],
    "광주광역시": ["0105050"],
    "전라남도": ["0105130"],
    "서울특별시": ["0105000"],
    "경기도": ["0105010"],
    "부산광역시": ["0105020"],
    "대구광역시": ["0105030"],
    "인천광역시": ["0105040"],
    "대전광역시": ["0105060"],
    "울산광역시": ["0105070"],
    "세종특별자치시": ["0105080"],
    "강원특별자치도": ["0105090"],
    "충청북도": ["0105100"],
    "충청남도": ["0105110"],
    "전북특별자치도": ["0105120"],
    "경상북도": ["0105140"],
    "경상남도": ["0105150"],
    "제주특별자치도": ["0105160"],
    "전국 전체": [
        "0105000", "0105010", "0105020", "0105030", "0105040", "0105050",
        "0105060", "0105070", "0105080", "0105090", "0105100", "0105110",
        "0105120", "0105130", "0105140", "0105150", "0105160"
    ]
}

ALL_REGIONAL_THEATERS = {
    "광주광역시": {
        "CGV": [
            "CGV 광주용봉", "CGV 광주충장로", "CGV 광주상무", "CGV 광주첨단",
            "CGV 광주하남", "CGV 광주금남로"
        ],
        "메가박스": [
            "메가박스 광주상무", "메가박스 광주하남", "메가박스 첨단", "메가박스 전대(광주)"
        ],
        "롯데시네마": [
            "롯데시네마 광주(백화점)", "롯데시네마 수완", "롯데시네마 충장로",
            "롯데시네마 광주광산", "롯데시네마 첨단"
        ],
        "기타 상영관": [
            "광주독립영화관", "광주극장", "국립아시아문화전당 극장3"
        ]
    },
    "전라남도": {
        "CGV": [
            "CGV 순천", "CGV 여수웅천", "CGV 여수신기", "CGV 목포",
            "CGV 목포하당", "CGV 광양", "CGV 나주", "CGV 해남"
        ],
        "메가박스": [
            "메가박스 목포", "메가박스 목포하당(포르모)", "메가박스 순천",
            "메가박스 남악", "메가박스 여수웅천"
        ],
        "롯데시네마": [
            "롯데시네마 여수웅천", "롯데시네마 순천", "롯데시네마 남악", "롯데시네마 무안"
        ],
        "기타 상영관": [
            "순천시네마", "여수작은영화관", "해남시네마", "고흥작은영화관"
        ]
    },
    "서울특별시": {
        "CGV": [
            "CGV 용산아이파크몰", "CGV 강남", "CGV 홍대", "CGV 왕십리",
            "CGV 여의도", "CGV 건대입구", "CGV 영등포", "CGV 신촌아트레온",
            "CGV 명동역씨네라이브러리", "CGV 동대문", "CGV 송파", "CGV 구로",
            "CGV 목동", "CGV 노원", "CGV 상봉", "CGV 중계", "CGV 불광",
            "CGV 천호", "CGV 강변", "CGV 대학로", "CGV 청담씨네시티", "CGV 피카디리1958"
        ],
        "메가박스": [
            "메가박스 코엑스", "메가박스 강남", "메가박스 홍대", "메가박스 성수",
            "메가박스 목동", "메가박스 상암월드컵경기장", "메가박스 신촌", "메가박스 동대문",
            "메가박스 군자", "메가박스 센트럴", "메가박스 이수", "메가박스 창동",
            "메가박스 마곡", "메가박스 송파파크하비오", "메가박스 아트나인"
        ],
        "롯데시네마": [
            "롯데시네마 월드타워", "롯데시네마 건대입구", "롯데시네마 에비뉴엘(명동)",
            "롯데시네마 김포공항", "롯데시네마 영등포", "롯데시네마 신도림", "롯데시네마 청량리",
            "롯데시네마 노원", "롯데시네마 수유", "롯데시네마 은평(롯데몰)", "롯데시네마 가산디지털",
            "롯데시네마 독산", "롯데시네마 브로드웨이(신사)", "롯데시네마 서울대입구", "롯데시네마 합정"
        ],
        "기타 상영관": [
            "KU시네마테크", "인디스페이스", "서울아트시네마", "CGV아트하우스(압구정·용산)", "씨네큐브 광화문"
        ]
    },
    "경기도": {
        "CGV": [
            "CGV 판교", "CGV 수원", "CGV 죽전", "CGV 일산", "CGV 평촌",
            "CGV 의정부", "CGV 소풍", "CGV 부천역", "CGV 안산", "CGV 동탄",
            "CGV 광교", "CGV 기흥", "CGV 서현", "CGV 야탑", "CGV 김포운양",
            "CGV 평택", "CGV 구리", "CGV 다산", "CGV 시흥", "CGV 배곧"
        ],
        "메가박스": [
            "메가박스 고양스타필드", "메가박스 하남스타필드", "메가박스 수원AK플라자",
            "메가박스 영통", "메가박스 백석", "메가박스 분당", "메가박스 킨텍스",
            "메가박스 안산중앙", "메가박스 의정부민락", "메가박스 구리역", "메가박스 남양주현대아울렛",
            "메가박스 파주출판도시", "메가박스 시흥석수", "메가박스 용인테크노밸리", "메가박스 평택비전"
        ],
        "롯데시네마": [
            "롯데시네마 수원", "롯데시네마 광명아울렛", "롯데시네마 부천역",
            "롯데시네마 평촌", "롯데시네마 안산", "롯데시네마 동탄", "롯데시네마 산본피트인",
            "롯데시네마 라페스타", "롯데시네마 주엽", "롯데시네마 의정부민락", "롯데시네마 구리",
            "롯데시네마 안양일번가", "롯데시네마 오산", "롯데시네마 성남중앙"
        ],
        "기타 상영관": [
            "백석벨라시타 시네마", "경기상상캠퍼스·독립영화관"
        ]
    },
    "부산광역시": {
        "CGV": [
            "CGV 센텀시티", "CGV 서면", "CGV 해운대", "CGV 아시아드",
            "CGV 남포", "CGV 대연", "CGV 동래", "CGV 덕천", "CGV 화명", "CGV 정관"
        ],
        "메가박스": [
            "메가박스 해운대(장산)", "메가박스 서면", "메가박스 덕천",
            "메가박스 부산대", "메가박스 사상", "메가박스 송도"
        ],
        "롯데시네마": [
            "롯데시네마 부산본점", "롯데시네마 센텀시티", "롯데시네마 광복",
            "롯데시네마 동래", "롯데시네마 해운대(장산)", "롯데시네마 서면(전포)",
            "롯데시네마 사상", "롯데시네마 대영", "롯데시네마 오시리아"
        ],
        "기타 상영관": [
            "영화의전당", "국도예술관", "무사이극장"
        ]
    },
    "대구광역시": {
        "CGV": [
            "CGV 대구아카데미", "CGV 대구스타디움", "CGV 대구한일",
            "CGV 칠곡", "CGV 대구월성", "CGV 대구수성", "CGV 대구현대"
        ],
        "메가박스": [
            "메가박스 대구신세계(동대구)", "메가박스 대구이시아폴리스",
            "메가박스 북대구(칠곡)", "메가박스 만경관"
        ],
        "롯데시네마": [
            "롯데시네마 동성로", "롯데시네마 성서", "롯데시네마 상인",
            "롯데시네마 율하", "롯데시네마 대구광장", "롯데시네마 프리미엄만경"
        ],
        "기타 상영관": [
            "오오극장", "동성아트홀"
        ]
    },
    "인천광역시": {
        "CGV": [
            "CGV 인천", "CGV 송도", "CGV 연수역", "CGV 부평",
            "CGV 계양", "CGV 인천논현", "CGV 청라"
        ],
        "메가박스": [
            "메가박스 송도", "메가박스 청라지젤", "메가박스 영종", "메가박스 검단"
        ],
        "롯데시네마": [
            "롯데시네마 인천터미널", "롯데시네마 부평역사", "롯데시네마 청라",
            "롯데시네마 인천아시아드", "롯데시네마 검단"
        ],
        "기타 상영관": [
            "영화공간주안", "애관극장"
        ]
    },
    "대전광역시": {
        "CGV": [
            "CGV 대전", "CGV 대전터미널", "CGV 유성노은", "CGV 탄방", "CGV 대전가오"
        ],
        "메가박스": [
            "메가박스 대전신세계 아트앤사이언스", "메가박스 대전유성", "메가박스 중앙로", "메가박스 대전현대아울렛"
        ],
        "롯데시네마": [
            "롯데시네마 대전센트럴", "롯데시네마 대전둔산", "롯데시네마 대전관저", "롯데시네마 대전역"
        ],
        "기타 상영관": [
            "대전아트시네마", "씨네인디유"
        ]
    },
    "울산광역시": {
        "CGV": ["CGV 울산삼산", "CGV 울산진장", "CGV 울산동구"],
        "메가박스": ["메가박스 울산", "메가박스 울산북구"],
        "롯데시네마": ["롯데시네마 울산성남", "롯데시네마 울산"]
    },
    "세종특별자치시": {
        "CGV": ["CGV 세종"],
        "메가박스": ["메가박스 세종나성", "메가박스 세종청사"],
        "롯데시네마": ["롯데시네마 세종"]
    },
    "강원특별자치도": {
        "CGV": ["CGV 춘천", "CGV 원주", "CGV 강릉", "CGV 인제", "CGV 속초"],
        "메가박스": ["메가박스 속초", "메가박스 남춘천", "메가박스 원주", "메가박스 강릉"],
        "롯데시네마": ["롯데시네마 원주무실", "롯데시네마 춘천", "롯데시네마 동해"]
    },
    "충청북도": {
        "CGV": ["CGV 청주(서문)", "CGV 청주지웰시티", "CGV 충주", "CGV 제천", "CGV 청주터미널"],
        "메가박스": ["메가박스 청주사창", "메가박스 충주", "메가박스 오창", "메가박스 청주충북대"],
        "롯데시네마": ["롯데시네마 청주용암", "롯데시네마 충주", "롯데시네마 청주성안길"]
    },
    "충청남도": {
        "CGV": ["CGV 천안터미널", "CGV 천안펜타포트", "CGV 아산", "CGV 서산", "CGV 당진", "CGV 홍성"],
        "메가박스": ["메가박스 천안", "메가박스 당진", "메가박스 공주", "메가박스 내포"],
        "롯데시네마": ["롯데시네마 천안아산역", "롯데시네마 서산", "롯데시네마 당진", "롯데시네마 아산터미널"]
    },
    "전북특별자치도": {
        "CGV": [
            "CGV 전주효자", "CGV 전주고사", "CGV 전주에코시티", "CGV 전주송천",
            "CGV 군산", "CGV 익산", "CGV 정읍", "CGV 남원"
        ],
        "메가박스": [
            "메가박스 전주(객사)", "메가박스 전주혁신", "메가박스 전주송천",
            "메가박스 군산", "메가박스 익산"
        ],
        "롯데시네마": [
            "롯데시네마 전주(백화점)", "롯데시네마 전주평화", "롯데시네마 전주송천",
            "롯데시네마 군산몰", "롯데시네마 익산모현"
        ],
        "기타 상영관": [
            "전주디지털독립영화관", "군산작은영화관"
        ]
    },
    "경상북도": {
        "CGV": ["CGV 포항", "CGV 구미", "CGV 경산", "CGV 안동", "CGV 김천", "CGV 상주"],
        "메가박스": ["메가박스 포항", "메가박스 구미강동", "메가박스 경주", "메가박스 안동"],
        "롯데시네마": ["롯데시네마 포항", "롯데시네마 구미공단", "롯데시네마 경주", "롯데시네마 영주"]
    },
    "경상남도": {
        "CGV": ["CGV 창원더시티", "CGV 마산", "CGV 김해", "CGV 진주", "CGV 거제", "CGV 양산"],
        "메가박스": ["메가박스 창원", "메가박스 김해", "메가박스 양산라피에스타", "메가박스 진주중안", "메가박스 통영"],
        "롯데시네마": ["롯데시네마 창원", "롯데시네마 김해부원", "롯데시네마 진주", "롯데시네마 거창", "롯데시네마 통영"]
    },
    "제주특별자치도": {
        "CGV": ["CGV 제주노형", "CGV 제주"],
        "메가박스": ["메가박스 제주삼화"],
        "롯데시네마": ["롯데시네마 제주연동", "롯데시네마 제주서귀포"]
    }
}

def normalize_title(title: str) -> str:
    return re.sub(r"[^0-9a-zA-Z가-힣]", "", str(title).lower())

def parse_yyyymmdd(raw_dt: str) -> str:
    digits = "".join(ch for ch in str(raw_dt or "") if ch.isdigit())
    return digits if len(digits) == 8 else ""

def find_exclusive_chain(movie_title: str) -> str | None:
    clean_title = str(movie_title).strip()
    if not clean_title:
        return None
    if clean_title in EXCLUSIVE_CHAINS:
        return EXCLUSIVE_CHAINS[clean_title]

    norm_input = normalize_title(clean_title)
    if not norm_input:
        return None

    for registered_title, chain_name in EXCLUSIVE_CHAINS.items():
        norm_reg = normalize_title(registered_title)
        if norm_reg and (norm_reg in norm_input or norm_input in norm_reg):
            return chain_name
    return None

def find_blocked_theaters(movie_title: str) -> set[str]:
    clean_title = str(movie_title).strip()
    if not clean_title:
        return set()
    if clean_title in NO_SCREENING_THEATERS_BY_MOVIE:
        return set(NO_SCREENING_THEATERS_BY_MOVIE[clean_title])

    norm_input = normalize_title(clean_title)
    if not norm_input:
        return set()

    matched = set()
    for registered_title, blocked_set in NO_SCREENING_THEATERS_BY_MOVIE.items():
        norm_reg = normalize_title(registered_title)
        if norm_reg and (norm_reg in norm_input or norm_input in norm_reg):
            matched.update(blocked_set)
    return matched

def get_alternative_theaters(
    theaters_df: pd.DataFrame,
    current_theater: str,
    preferred_brand: str | None = None,
    limit: int = 4
) -> list[str]:
    if theaters_df.empty:
        return []

    candidates = theaters_df[theaters_df["theater_name"] != current_theater].copy()
    if preferred_brand:
        brand_matched = candidates[candidates["brand"] == preferred_brand]
        if not brand_matched.empty:
            candidates = brand_matched

    candidates = candidates.sort_values(by="capacity_weight", ascending=False)
    return candidates["theater_name"].head(limit).tolist()

def find_manual_open_date(movie_title: str) -> str:
    clean_title = str(movie_title).strip()
    if not clean_title:
        return ""
    if clean_title in MANUAL_OPEN_DATES:
        return parse_yyyymmdd(MANUAL_OPEN_DATES[clean_title])

    norm_input = normalize_title(clean_title)
    if not norm_input:
        return ""

    for registered_title, dt_str in MANUAL_OPEN_DATES.items():
        norm_reg = normalize_title(registered_title)
        if norm_reg and (norm_reg in norm_input or norm_input in norm_reg):
            return parse_yyyymmdd(dt_str)
    return ""

def apply_capacity_weights(df_t: pd.DataFrame) -> pd.DataFrame:
    df_out = df_t.drop_duplicates(subset=["theater_name"]).reset_index(drop=True)
    total = len(df_out)
    base_weights = [
        round(1.18 - (idx / max(1, total - 1)) * 0.28, 2) for idx in range(total)
    ]
    weights = []
    for idx, row in df_out.iterrows():
        t_name = str(row["theater_name"])
        if t_name in THEATER_CAPACITY_OVERRIDES:
            weights.append(float(THEATER_CAPACITY_OVERRIDES[t_name]))
        else:
            weights.append(base_weights[idx])
    df_out["capacity_weight"] = weights
    return df_out

def build_catalog_theaters(region_label: str, area_codes: list[str]) -> pd.DataFrame:
    default_code = area_codes[0] if area_codes else "0105000"
    rows = []

    if region_label == "전남광주통합특별시 (광주+전남)":
        target_regions = ["광주광역시", "전라남도"]
    elif region_label == "전국 전체":
        target_regions = list(ALL_REGIONAL_THEATERS.keys())
    else:
        target_regions = [region_label]

    for r_name in target_regions:
        brand_map = ALL_REGIONAL_THEATERS.get(r_name, {})
        for brand, names in brand_map.items():
            for name in names:
                rows.append({
                    "theater_name": name,
                    "region_code": default_code,
                    "brand": brand
                })

    if not rows:
        short_region = region_label.split(" ")[0]
        for brand, prefix in [("CGV", "CGV"), ("메가박스", "메가박스"), ("롯데시네마", "롯데시네마")]:
            rows.append({
                "theater_name": f"{prefix} {short_region}점",
                "region_code": default_code,
                "brand": brand
            })

    return apply_capacity_weights(pd.DataFrame(rows))

def detect_brand(name: str) -> str:
    upper_name = str(name).upper()
    if "CGV" in upper_name:
        return "CGV"
    if "메가박스" in str(name) or "MEGABOX" in upper_name:
        return "메가박스"
    if "롯데시네마" in str(name) or "LOTTE" in upper_name:
        return "롯데시네마"
    return "기타 상영관"

@st.cache_data(ttl=3600)
def fetch_kobis_data(api_key, area_codes, days=21):
    data_list = []
    last_error = None

    for i in range(1, days + 1):
        target_date = datetime.now() - timedelta(days=i)
        date_str = target_date.strftime("%Y%m%d")
        weekday = target_date.weekday()
        is_sat = 1 if weekday == 5 else 0
        is_sun = 1 if weekday == 6 else 0

        day_items = []
        for code in area_codes:
            url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/boxoffice/"
                f"searchDailyBoxOfficeList.json?key={api_key}&targetDt={date_str}"
            )
            if code:
                url += f"&wideAreaCd={code}"
            try:
                res = requests.get(url, timeout=8)
                if res.status_code == 200:
                    payload = res.json()
                    if "faultInfo" in payload:
                        last_error = payload["faultInfo"].get("message", str(payload["faultInfo"]))
                        continue
                    box_list = payload.get("boxOfficeResult", {}).get("dailyBoxOfficeList", [])
                    for item in box_list:
                        day_items.append({
                            "date": date_str,
                            "movie_name": item.get("movieNm"),
                            "open_dt": item.get("openDt", ""),
                            "screen_count": int(item.get("scrnCnt", 0)),
                            "show_count": int(item.get("showCnt", 0)),
                            "is_saturday": is_sat,
                            "is_sunday": is_sun,
                            "audience_count": int(item.get("audiCnt", 0))
                        })
                else:
                    last_error = f"HTTP {res.status_code}"
            except Exception as e:
                last_error = str(e)
                continue

        if not day_items:
            fallback_url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/boxoffice/"
                f"searchDailyBoxOfficeList.json?key={api_key}&targetDt={date_str}"
            )
            try:
                res = requests.get(fallback_url, timeout=8)
                if res.status_code == 200:
                    payload = res.json()
                    if "faultInfo" in payload:
                        last_error = payload["faultInfo"].get("message", str(payload["faultInfo"]))
                    else:
                        box_list = payload.get("boxOfficeResult", {}).get("dailyBoxOfficeList", [])
                        for item in box_list:
                            day_items.append({
                                "date": date_str,
                                "movie_name": item.get("movieNm"),
                                "open_dt": item.get("openDt", ""),
                                "screen_count": int(item.get("scrnCnt", 0)),
                                "show_count": int(item.get("showCnt", 0)),
                                "is_saturday": is_sat,
                                "is_sunday": is_sun,
                                "audience_count": int(item.get("audiCnt", 0))
                            })
            except Exception as e:
                last_error = str(e)

        data_list.extend(day_items)

    df_raw = pd.DataFrame(data_list)
    if df_raw.empty:
        return df_raw, last_error

    return df_raw.groupby(["date", "movie_name", "is_saturday", "is_sunday"], as_index=False).agg({
        "open_dt": "first",
        "screen_count": "sum",
        "show_count": "sum",
        "audience_count": "sum"
    }), None

@st.cache_data(ttl=3600)
def fetch_kobis_movie_catalog(api_key):
    """박스오피스 10위권 외 상영작 및 개봉 예정작을 KOBIS 영화목록 API에서 자동 수집"""
    today = datetime.now().date()
    start_bound = today - timedelta(days=45)
    end_bound = today + timedelta(days=45)

    years = sorted({start_bound.year, end_bound.year})
    catalog_items = []

    for yr in years:
        for page in range(1, 5):
            url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/movie/"
                f"searchMovieList.json?key={api_key}&openStartDt={yr}&openEndDt={yr}&curPage={page}&itemPerPage=100"
            )
            try:
                res = requests.get(url, timeout=8)
                if res.status_code != 200:
                    break
                m_list = res.json().get("movieListResult", {}).get("movieList", [])
                if not m_list:
                    break

                for m in m_list:
                    name = str(m.get("movieNm", "")).strip()
                    open_dt = parse_yyyymmdd(m.get("openDt", ""))
                    genre = str(m.get("genreAlt", ""))
                    prdt_stat = str(m.get("prdtStatNm", ""))

                    if not name or not open_dt or "성인물" in genre or "에로" in genre:
                        continue
                    if prdt_stat not in ["개봉", "개봉예정"]:
                        continue

                    try:
                        dt_obj = datetime.strptime(open_dt, "%Y%m%d").date()
                    except ValueError:
                        continue

                    if start_bound <= dt_obj <= end_bound:
                        catalog_items.append({
                            "movie_name": name,
                            "open_dt": open_dt,
                            "prdt_stat": prdt_stat
                        })
            except Exception:
                break

    if not catalog_items:
        return pd.DataFrame(columns=["movie_name", "open_dt", "prdt_stat"])

    df_cat = pd.DataFrame(catalog_items).drop_duplicates(subset=["movie_name"]).sort_values(
        by="open_dt", ascending=False
    ).reset_index(drop=True)
    return df_cat

@st.cache_data(ttl=86400)
def fetch_all_theaters(api_key, region_label, area_codes):
    catalog_df = build_catalog_theaters(region_label, area_codes)
    api_rows = []
    for code in area_codes:
        page = 1
        while True:
            url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/theater/"
                f"searchTheaterList.json?key={api_key}&wideAreaCd={code}&curPage={page}&itemPerPage=100"
            )
            try:
                res = requests.get(url, timeout=8)
                if res.status_code != 200:
                    break
                result = res.json().get("theaterListResult", {})
                tot_cnt = int(result.get("totCnt", 0))
                t_list = result.get("theaterList", [])
                if not t_list:
                    break
                for t in t_list:
                    name = t.get("theaterNm")
                    if name:
                        api_rows.append({
                            "theater_name": name,
                            "region_code": code,
                            "brand": detect_brand(name)
                        })
                if page * 100 >= tot_cnt:
                    break
                page += 1
            except Exception:
                break

    if api_rows:
        df_api = pd.DataFrame(api_rows).drop_duplicates(subset=["theater_name"]).reset_index(drop=True)
        merged = pd.concat([catalog_df[["theater_name", "region_code", "brand"]], df_api], ignore_index=True)
        return apply_capacity_weights(merged)

    return catalog_df

def train_model(df):
    X = df[["screen_count", "show_count", "is_saturday", "is_sunday"]]
    y = df["audience_count"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False))
            ]), ["screen_count", "show_count"]),
            ("pass", "passthrough", ["is_saturday", "is_sunday"])
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge(alpha=1.0))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    model.fit(X, y)
    return model, r2, mae

# 상단 히어로 배너
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">KOBIS BOX OFFICE & MOVIE CATALOG × RIDGE REGRESSION</div>
    <div class="hero-title">🎬 주말·주중 영화 예매 실패 방지 & 극장별 혼잡도 예측</div>
    <div class="hero-sub">
        권역별 박스오피스 예측 모델과 <b>KOBIS 최신 개봉·예정작 목록</b>에 <b>지점 체감 가중치·특전·단독/미상영 지점·권역 차등 응원상영·시간대 성향</b>을 결합해 좌석 매진과 헛걸음 위험을 사전에 진단합니다.
    </div>
</div>
""", unsafe_allow_html=True)

if "pending_brand_sync" in st.session_state:
    st.session_state["selected_brand_state"] = st.session_state.pop("pending_brand_sync")

if "selected_brand_state" not in st.session_state:
    st.session_state["selected_brand_state"] = "전체"

with st.sidebar:
    st.markdown("### 🔍 예매 조건 설정")
    selected_region = st.selectbox("1. 권역 선택", list(REGION_CODES.keys()), key="selected_region_state")
    area_codes = REGION_CODES[selected_region]

    if "custom_theaters" not in st.session_state:
        st.session_state.custom_theaters = []

    df_theaters = fetch_all_theaters(API_KEY, selected_region, area_codes).copy()
    if st.session_state.custom_theaters:
        df_custom = pd.DataFrame(st.session_state.custom_theaters)
        df_theaters = pd.concat([df_custom, df_theaters], ignore_index=True).drop_duplicates(subset=["theater_name"]).reset_index(drop=True)

    brand_options = ["전체", "CGV", "메가박스", "롯데시네마", "기타 상영관"]
    selected_brand = st.selectbox("1-1. 영화관 브랜드 선택", brand_options, key="selected_brand_state")

    if selected_brand != "전체":
        filtered_theaters = df_theaters[df_theaters["brand"] == selected_brand].reset_index(drop=True)
    else:
        filtered_theaters = df_theaters

    if filtered_theaters.empty:
        filtered_theaters = pd.DataFrame([{
            "theater_name": f"{selected_brand} ({selected_region.split(' ')[0]})",
            "region_code": area_codes[0],
            "brand": selected_brand,
            "capacity_weight": 1.0
        }])

    theater_names = filtered_theaters["theater_name"].tolist()
    selected_theater = st.selectbox(
        "2. 방문 예정 영화관 선택",
        theater_names,
        key=f"theater_select_{selected_brand}_{selected_region}"
    )

    with st.expander("➕ 목록에 없는 영화관 직접 추가"):
        custom_name = st.text_input("영화관 이름 입력", key="custom_theater_input")
        if st.button("목록에 추가", key="add_custom_theater_btn") and custom_name.strip():
            clean_name = custom_name.strip()
            st.session_state.custom_theaters.append({
                "theater_name": clean_name,
                "region_code": area_codes[0],
                "brand": detect_brand(clean_name),
                "capacity_weight": 1.0
            })
            st.rerun()

    today = datetime.now().date()
    days_ahead = (5 - today.weekday()) % 7
    default_sat = today + timedelta(days=days_ahead)
    target_date = st.date_input("3. 관람 희망 날짜", value=default_sat, key="target_date_state")
    is_weekend_selected = target_date.weekday() in [5, 6]

with st.spinner(f"[{selected_region}] KOBIS 박스오피스 및 최신 개봉·예정작 목록을 불러오는 중입니다..."):
    df, api_err = fetch_kobis_data(API_KEY, area_codes, days=21)
    df_catalog_movies = fetch_kobis_movie_catalog(API_KEY)

if df.empty:
    st.error("데이터를 불러오지 못했습니다. KOBIS API 키가 올바르게 입력되었는지 확인해주세요.")
    if api_err:
        st.warning(f"상세 응답/오류: {api_err}")
else:
    model, r2, mae = train_model(df)

    boxoffice_movies = list(df.sort_values(by=["date", "audience_count"], ascending=[False, False])["movie_name"].unique())
    catalog_open_map = {}
    extra_catalog_movies = []
    if not df_catalog_movies.empty:
        for _, row in df_catalog_movies.iterrows():
            m_name = str(row["movie_name"]).strip()
            catalog_open_map[m_name] = parse_yyyymmdd(row.get("open_dt", ""))
            if m_name not in boxoffice_movies:
                extra_catalog_movies.append(m_name)

    recent_movies = boxoffice_movies + extra_catalog_movies
    chain_options = ["전체 상영", "CGV 단독", "메가박스 단독", "롯데시네마 단독"]

    def sync_with_movie():
        current_movie = st.session_state.get("selected_movie_box", "")
        manual_val = st.session_state.get("manual_movie_box", "").strip()
        if manual_val:
            current_movie = manual_val
        chain = find_exclusive_chain(current_movie)
        if chain in ["CGV", "메가박스", "롯데시네마"]:
            st.session_state["selected_scope_state"] = f"{chain} 단독"
            st.session_state["pending_brand_sync"] = chain
        else:
            st.session_state["selected_scope_state"] = "전체 상영"

    if "selected_scope_state" not in st.session_state:
        init_movie = recent_movies[0] if len(recent_movies) > 0 else ""
        init_chain = find_exclusive_chain(init_movie)
        st.session_state["selected_scope_state"] = (
            f"{init_chain} 단독" if init_chain in ["CGV", "메가박스", "롯데시네마"] else "전체 상영"
        )
        if init_chain in ["CGV", "메가박스", "롯데시네마"] and st.session_state.get("selected_brand_state") == "전체":
            st.session_state["selected_brand_state"] = init_chain

    # 영화 & 상영 조건 설정 영역
    st.markdown('<div class="section-title">🎞️ 관람 작품 및 상영 조건</div>', unsafe_allow_html=True)
    m_col1, m_col2, m_col3 = st.columns([1.4, 1.2, 1.0])
    with m_col1:
        selected_movie = st.selectbox(
            f"4. 관람할 영화 선택 (박스오피스·최신/예정작 {len(recent_movies)}편)",
            recent_movies,
            key="selected_movie_box",
            on_change=sync_with_movie
        )
    with m_col2:
        manual_movie = st.text_input(
            "목록에 없는 영화·개봉 예정작 직접 입력",
            key="manual_movie_box",
            on_change=sync_with_movie
        )
    if manual_movie.strip():
        selected_movie = manual_movie.strip()

    effective_movie_for_chain = manual_movie.strip() if manual_movie.strip() else selected_movie
    detected_chain = find_exclusive_chain(effective_movie_for_chain)
    if st.session_state.get("last_auto_chain_movie") != effective_movie_for_chain:
        st.session_state["last_auto_chain_movie"] = effective_movie_for_chain
        if detected_chain in ["CGV", "메가박스", "롯데시네마"]:
            st.session_state["selected_scope_state"] = f"{detected_chain} 단독"
            st.session_state["pending_brand_sync"] = detected_chain
            st.rerun()

    with m_col3:
        selected_scope = st.selectbox(
            "상영 형태 (독점작 자동 전환)",
            chain_options,
            key="selected_scope_state"
        )

    status_key = f"theater_status_{selected_theater}"
    pending_status_key = f"pending_status_{selected_theater}"
    if pending_status_key in st.session_state:
        st.session_state[status_key] = st.session_state.pop(pending_status_key)

    sync_pair = f"{selected_movie}__{selected_theater}"
    if st.session_state.get("last_auto_status_pair") != sync_pair:
        st.session_state["last_auto_status_pair"] = sync_pair
        blocked_theaters = find_blocked_theaters(selected_movie)
        if selected_theater in blocked_theaters:
            st.session_state[pending_status_key] = "해당 지점 상영 안 함 (미상영/회차 없음)"
            st.rerun()

    col_opt1, col_opt2, col_opt3 = st.columns([2, 1.3, 1.1])
    with col_opt1:
        theater_status = st.radio(
            "선택 지점 상영·특전 운영 상태",
            [
                "정상 상영 · 특전 지급 지점",
                "상영하지만 특전 미지급 지점",
                "해당 지점 상영 안 함 (미상영/회차 없음)"
            ],
            index=0,
            horizontal=True,
            key=status_key
        )
    with col_opt2:
        time_slot_pref = st.selectbox(
            "관람 희망 시간대 성향",
            [
                "오후·저녁 황금시간대",
                "조조·오전 회차",
                "심야·막차 회차"
            ],
            index=0,
            key=f"time_slot_{selected_theater}"
        )
    with col_opt3:
        st.write("")
        is_cheering_session = st.checkbox(
            "응원상영·싱어롱 특별 회차",
            value=False,
            key=f"cheering_{selected_movie}_{selected_theater}"
        )

    is_no_screening = theater_status == "해당 지점 상영 안 함 (미상영/회차 없음)"
    is_no_goods_branch = theater_status == "상영하지만 특전 미지급 지점"

    active_exclusive_brand = None
    if selected_scope == "CGV 단독":
        active_exclusive_brand = "CGV"
    elif selected_scope == "메가박스 단독":
        active_exclusive_brand = "메가박스"
    elif selected_scope == "롯데시네마 단독":
        active_exclusive_brand = "롯데시네마"

    theater_row = filtered_theaters[filtered_theaters["theater_name"] == selected_theater].iloc[0]
    theater_brand = str(theater_row.get("brand") or detect_brand(selected_theater))
    effective_brand = selected_brand if selected_brand != "전체" else theater_brand

    is_chain_mismatch = (
        active_exclusive_brand is not None
        and effective_brand != active_exclusive_brand
    )
    is_chain_matched = (
        active_exclusive_brand is not None
        and effective_brand == active_exclusive_brand
    )

    alt_theaters = get_alternative_theaters(
        df_theaters,
        current_theater=selected_theater,
        preferred_brand=active_exclusive_brand,
        limit=4
    )
    alt_text = ", ".join(alt_theaters) if alt_theaters else "권역 내 다른 지점"

    if is_chain_mismatch:
        st.warning(
            f"⚠️ **[{active_exclusive_brand} 단독 상영작 알림]** '{selected_movie}'은(는) **{active_exclusive_brand}** 단독 상영으로 설정되어 있어, "
            f"선택하신 **{selected_theater}**({effective_brand})에서는 상영하지 않거나 예매가 불가할 수 있습니다. "
            f"(권역 내 추천 지점: **{alt_text}**)"
        )

    if is_no_screening:
        st.error(
            f"🚫 **[해당 지점 상영 안 함]** '{selected_movie}'은(는) 선택한 **{selected_theater}**({effective_brand})에 상영 편성이 없을 수 있습니다. "
            f"권역 내 대안 지점(**{alt_text}**)의 시간표를 확인해 보세요."
        )
    elif is_no_goods_branch:
        st.warning(
            f"📦 **[특전 미지급 지점 알림]** '{selected_theater}'은(는) 상영하더라도 특전 배부 대상이 아니거나 물량이 없는 지점일 수 있습니다."
        )

    capital_regions = {"서울특별시", "경기도", "인천광역시"}
    is_capital_region = selected_region in capital_regions
    cheering_weight = 10 if is_capital_region else 5

    movie_df = df[df["movie_name"] == selected_movie].sort_values(by="date", ascending=False)

    expected_scale = "일반 (권역 중앙값)"
    if movie_df.empty:
        expected_scale = st.radio(
            "박스오피스 외 상영작·개봉 예정작 예상 규모",
            ["소규모·아트", "일반 (권역 중앙값)", "초대형 기대작"],
            index=1,
            horizontal=True
        )

    manual_dt = find_manual_open_date(selected_movie)
    catalog_dt = catalog_open_map.get(selected_movie, "")
    if not movie_df.empty:
        latest_row = movie_df.iloc[0]
        feat_screen = latest_row["screen_count"]
        feat_show = latest_row["show_count"]
        data_source_note = "KOBIS 최근 박스오피스 이력 기반"
        kobis_dt = parse_yyyymmdd(latest_row.get("open_dt", ""))
        open_dt_str = manual_dt or kobis_dt or catalog_dt
    else:
        med_screen = int(round(df["screen_count"].median()))
        med_show = int(round(df["show_count"].median()))
        scale_mult = {
            "소규모·아트": 0.65,
            "일반 (권역 중앙값)": 1.0,
            "초대형 기대작": 1.65
        }.get(expected_scale, 1.0)
        feat_screen = max(1, int(round(med_screen * scale_mult)))
        feat_show = max(1, int(round(med_show * scale_mult)))
        source_tag = "KOBIS 영화목록 등록작" if catalog_dt else "직접 입력·개봉 예정 영화"
        data_source_note = f"{source_tag} ({expected_scale} 기준 추정)"
        open_dt_str = manual_dt or catalog_dt

    auto_week = 1
    auto_week_msg = None
    is_pre_release = False

    if len(open_dt_str) == 8 and open_dt_str.isdigit():
        open_date_obj = datetime.strptime(open_dt_str, "%Y%m%d").date()
        diff_days = (target_date - open_date_obj).days
        if diff_days < 0:
            is_pre_release = True
            auto_week = 1
            auto_week_msg = f"개봉 예정작 (개봉일 {open_date_obj} 기준 {abs(diff_days)}일 전 · {expected_scale} 추정)"
        else:
            auto_week = min(8, (diff_days // 7) + 1)
            auto_week_msg = f"개봉일({open_date_obj}) 기준 관람일 {diff_days + 1}일차 → {auto_week}주차 자동 반영"
    elif movie_df.empty:
        auto_week_msg = f"개봉 예정·직접 입력 영화 ({expected_scale} · 개봉일 미등록 시 1주차 기준)"

    if auto_week_msg:
        st.caption(f"📅 {auto_week_msg}")

    with st.sidebar:
        st.divider()
        st.markdown("### 🎁 특전(굿즈) 옵션")

        if is_weekend_selected:
            schedule_options = [
                "없음 (일반 관람)",
                "주말 특전 (토·일 한정)",
                "주중 시작 잔여 특전 (주중~주말 연계)",
                "주중 + 주말 상시 특전"
            ]
        else:
            schedule_options = [
                "없음 (일반 관람)",
                "주중 특전 (월~금 한정)",
                "주중 + 주말 상시 특전"
            ]

        goods_schedule = st.radio(
            "특전 지급 시기 선택",
            schedule_options,
            index=1,
            key=f"sched_radio_{target_date.isoformat()}"
        )
        has_goods = (goods_schedule != "없음 (일반 관람)") and (not is_no_goods_branch) and (not is_no_screening)

        week_options = [f"{w}주차 특전" for w in range(1, 9)]
        goods_type = st.selectbox(
            "주차별 특전 선택",
            week_options,
            index=auto_week - 1,
            disabled=not has_goods,
            key=f"week_select_{selected_movie}_{target_date}_{auto_week}"
        )

    weekday = target_date.weekday()
    is_weekend_day = weekday in [5, 6]
    is_sat = 1 if weekday == 5 else 0
    is_sun = 1 if weekday == 6 else 0

    input_df = pd.DataFrame([{
        "screen_count": feat_screen,
        "show_count": feat_show,
        "is_saturday": is_sat,
        "is_sunday": is_sun
    }])

    pred_region_audience = max(0, int(round(model.predict(input_df)[0])))

    theater_weight = float(theater_row["capacity_weight"])
    is_custom_weighted = selected_theater in THEATER_CAPACITY_OVERRIDES
    num_theaters = max(1, len(df_theaters))

    show_cnt = max(1, feat_show)
    estimated_theater_audience = 0 if is_no_screening else int(round((pred_region_audience / num_theaters) * theater_weight))
    per_show_load = (pred_region_audience / show_cnt) * theater_weight
    base_score = int((per_show_load / 140) * 100)

    goods_bonus = 0
    goods_matched = False

    if has_goods:
        week_num = 1
        for w in range(1, 9):
            if goods_type.startswith(f"{w}주차"):
                week_num = w
                break
        raw_bonus = max(4, 24 - week_num * 2)
        if goods_schedule == "주중 시작 잔여 특전 (주중~주말 연계)":
            raw_bonus = max(2, raw_bonus - 4)
        goods_matched = True
        goods_bonus = raw_bonus

    exclusive_bonus = 6 if (is_chain_matched and not is_no_screening) else 0
    cheering_bonus = cheering_weight if (is_cheering_session and not is_no_screening) else 0

    time_slot_delta = 0
    if not is_no_screening:
        if time_slot_pref == "오후·저녁 황금시간대":
            time_slot_delta = 6
        elif time_slot_pref == "조조·오전 회차":
            time_slot_delta = -6
        elif time_slot_pref == "심야·막차 회차":
            time_slot_delta = -4

    if is_no_screening:
        congestion_score = 0
    else:
        congestion_score = min(
            100,
            max(5, base_score + goods_bonus + exclusive_bonus + cheering_bonus + time_slot_delta)
        )

    # 카드형 3단 대시보드 요약
    st.divider()
    day_label = "주말" if is_weekend_day else "주중"

    if is_no_screening:
        risk_class = "risk-none"
        risk_badge_html = '<span class="chip">미상영 지점</span>'
        risk_display = "미상영"
        bar_color = "#94a3b8"
    elif congestion_score >= 75:
        risk_class = "risk-high"
        risk_badge_html = '<span class="chip chip-red">🚨 매진·소진 위험 높음</span>'
        risk_display = f"{congestion_score}%"
        bar_color = "linear-gradient(90deg, #f97316, #ef4444)"
    elif congestion_score >= 45:
        risk_class = "risk-mid"
        risk_badge_html = '<span class="chip" style="background:#fef3c7;color:#92400e;border-color:#fde68a;">⚠️ 보통 혼잡</span>'
        risk_display = f"{congestion_score}%"
        bar_color = "linear-gradient(90deg, #eab308, #f59e0b)"
    else:
        risk_class = "risk-low"
        risk_badge_html = '<span class="chip chip-green">✨ 예매 여유</span>'
        risk_display = f"{congestion_score}%"
        bar_color = "linear-gradient(90deg, #34d399, #10b981)"

    chips = []
    if is_no_screening:
        chips.append('<span class="chip">해당 지점 편성 없음</span>')
    elif is_no_goods_branch:
        chips.append('<span class="chip">특전 미지급 지점</span>')
    if goods_matched:
        chips.append(f'<span class="chip chip-red">🎁 {html.escape(goods_type)} +{goods_bonus}%</span>')
    if exclusive_bonus > 0:
        chips.append(f'<span class="chip chip-blue">🎟️ {html.escape(str(active_exclusive_brand))} 단독 +{exclusive_bonus}%</span>')
    if cheering_bonus > 0:
        region_tag = "수도권" if is_capital_region else "비수도권"
        chips.append(f'<span class="chip chip-red">📣 응원상영({region_tag}) +{cheering_bonus}%</span>')
    if not is_no_screening and time_slot_delta != 0:
        sign = "+" if time_slot_delta > 0 else ""
        slot_short = time_slot_pref.split(" ")[0]
        chip_cls = "chip-red" if time_slot_delta > 0 else "chip-green"
        chips.append(f'<span class="chip {chip_cls}">🕒 {html.escape(slot_short)} {sign}{time_slot_delta}%</span>')
    if not chips:
        chips.append('<span class="chip">기본 수요 기준</span>')

    chips_html = "".join(chips)
    theater_aud_display = "0명" if is_no_screening else f"{estimated_theater_audience:,}명"
    weight_note = "지점 체감 보정" if is_custom_weighted else "권역 기본 배분"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">📊 {html.escape(selected_region)} 예상 {day_label} 관객</div>
            <div class="kpi-value">{pred_region_audience:,}명</div>
            <div class="kpi-sub">스크린 {feat_screen}개 · 상영 {feat_show}회 기준</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">🏢 {html.escape(selected_theater)} 예상 방문</div>
            <div class="kpi-value">{theater_aud_display}</div>
            <div class="kpi-sub">권역 {num_theaters}개관 · 가중치 ×{theater_weight:.2f} ({weight_note})</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="kpi-card {risk_class}">
            <div class="kpi-label">🔥 선택 극장 매진 위험도</div>
            <div class="kpi-value">{risk_display} {risk_badge_html}</div>
            <div class="chip-row">{chips_html}</div>
        </div>
        """, unsafe_allow_html=True)

    # 분석 및 가이드 섹션
    st.markdown(f"""
    <div class="section-card" style="margin-top: 1rem;">
        <div class="section-title">📍 [{html.escape(selected_theater)}] 예매 분석 및 실패 방지 가이드</div>
        <div class="gauge-wrap">
            <div class="gauge-fill" style="width: {0 if is_no_screening else congestion_score}%; background: {bar_color};"></div>
        </div>
        <div style="font-size: 0.82rem; color: #64748b;">
            🕒 선택한 시간대 성향: <b>{html.escape(time_slot_pref)}</b> · 지점 가중치: <b>×{theater_weight:.2f}</b> ({html.escape(weight_note)}) · 정확한 회차 시각과 잔여 좌석은 각 극장 앱 시간표에서 확인해 주세요.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if is_no_screening:
        st.markdown(f"""
        <div class="guide-box danger">
            <div class="guide-title">🚫 상영 편성 없음 (미상영 지점)</div>
            선택하신 <b>{html.escape(selected_theater)}</b>에서는 '{html.escape(selected_movie)}' 상영 회차가 없거나 편성되지 않았을 수 있습니다.<br>
            👉 <b>권역 내 대안 지점 추천:</b> {html.escape(alt_text)}
        </div>
        """, unsafe_allow_html=True)
    else:
        notes = []
        if is_chain_mismatch:
            notes.append(f"• <b>단독 상영 안내:</b> {html.escape(str(active_exclusive_brand))} 단독 상영작이므로 <b>{html.escape(alt_text)}</b> 등 해당 체인 지점을 우선 확인해 주세요.")
        if is_no_goods_branch:
            notes.append("• <b>특전 미지급 지점:</b> 특전 수령 집중 보정이 제외되었습니다. 굿즈 수령이 목적이라면 지급 지점을 확인해 주세요.")
        elif goods_matched:
            if is_pre_release:
                notes.append(f"• <b>{html.escape(goods_schedule)} · {html.escape(goods_type)}:</b> 개봉일 이전 사전 이벤트 적용 시 위험도가 <b>+{goods_bonus}%</b> 상승할 수 있습니다.")
            else:
                notes.append(f"• <b>{html.escape(goods_schedule)} · {html.escape(goods_type)}:</b> 특전 수령 목적 관객 집중으로 일반 회차보다 위험도가 <b>+{goods_bonus}%</b> 상승합니다.")
        if is_cheering_session:
            notes.append(f"• <b>응원상영·싱어롱 (+{cheering_bonus}% · {html.escape(selected_region)}):</b> 오픈 직후 좌석 선점이 빠르므로 예매 알림과 응원봉·발성 규정을 미리 확인하세요.")

        if congestion_score >= 75:
            box_cls = "danger"
            g_title = f"🚨 매진·특전 소진 위험 높음 ({congestion_score}%)"
            tips = [
                f"• <b>시간대 분산:</b> 특전·응원상영이 목적이라면 해당 요일 <b>조조·오전 회차</b>나 추가 개설 회차를 노려보세요.",
                f"• <b>요일 분산:</b> 특전이 필요 없다면 지급 기간을 피한 일반 회차로 이동하면 훨씬 여유롭습니다.",
                f"• <b>극장 분산:</b> <b>{html.escape(alt_text)}</b> 등 권역 내 다른 지점의 잔여석·특전 현황도 함께 비교해 보세요."
            ]
        elif congestion_score >= 45:
            box_cls = "warn"
            g_title = f"⚠️ 보통 혼잡 ({congestion_score}%) — 인기 회차 조기 마감 주의"
            tips = [
                f"• <b>사전 예매 권장:</b> 상영 1~2일 전 미리 좌석을 확보하고 극장 앱에서 특전 잔여 수량을 확인하세요.",
                f"• <b>대안 지점 비교:</b> <b>{html.escape(alt_text)}</b> 회차와 함께 비교하면 원하는 좌석 확보 확률이 높아집니다."
            ]
        else:
            box_cls = "safe"
            g_title = f"✨ 예매 여유 ({congestion_score}%) — 안정적인 좌석·특전 확보 가능"
            tips = [
                f"• <b>쾌적한 관람 가능:</b> '{html.escape(selected_theater)}'에서는 비교적 여유롭게 원하는 좌석과 특전을 확보할 수 있습니다."
            ]

        all_lines = "<br>".join(notes + tips)
        st.markdown(f"""
        <div class="guide-box {box_cls}">
            <div class="guide-title">{g_title}</div>
            {all_lines}
        </div>
        """, unsafe_allow_html=True)

    with st.expander("📊 모델 성능 평가, 공식 극장 목록 및 학습 데이터 요약"):
        st.write(f"- **예측 기준:** `{data_source_note}`")
        st.write(f"- **결정계수 ($R^2$):** `{r2:.3f}` / **평균절대오차 (MAE):** `{int(mae):,}명`")
        st.write(f"- **등록 극장 수({selected_region}):** `{num_theaters}개관` / **자동 수집 영화 수:** `{len(recent_movies)}편` / **선택 지점 가중치:** `×{theater_weight:.2f}`")
        st.write("- **적용 파이프라인:** `StandardScaler` → `PolynomialFeatures(degree=2)` → `Ridge(alpha=1.0)` + KOBIS 영화목록(`searchMovieList`)·지점 체감 가중치·개봉일 주차·특전·단독/미상영 지점·권역별 응원상영·시간대 성향 가중치 보정")
        if not movie_df.empty:
            st.dataframe(movie_df[["date", "movie_name", "open_dt", "screen_count", "show_count", "audience_count"]].head(10), use_container_width=True)
