# 기준선 에이전트: LaQTeacherSparseAgent(학생 + 교사 서버 + B2D PID) 그대로 + torch 1.13 호환 패치만.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch113_compat  # noqa: E402,F401
from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent  # noqa: E402


def get_entry_point():
    return "LaQTeacherSparseAgent"
