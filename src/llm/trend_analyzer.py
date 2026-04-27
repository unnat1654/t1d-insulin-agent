"""Trend analysis module for computing glucose metrics from history."""

from __future__ import annotations

import numpy as np
from typing import Any


def compute_slope(values: list[float]) -> float:
    """
    Compute simple linear regression slope for trend direction.
    
    Args:
        values: List of blood glucose values
        
    Returns:
        Slope value (positive = rising, negative = falling)
    """
    if len(values) < 2:
        return 0.0
    
    x = np.arange(len(values))
    y = np.array(values)
    
    # Simple linear regression
    n = len(values)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xy = np.sum(x * y)
    sum_x2 = np.sum(x * x)
    
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x) if (n * sum_x2 - sum_x * sum_x) != 0 else 0.0
    
    return float(slope)


def compute_variability(values: list[float]) -> float:
    """
    Compute coefficient of variation (CV) as a measure of glucose variability.
    
    Args:
        values: List of blood glucose values
        
    Returns:
        CV percentage (standard deviation / mean * 100)
    """
    if len(values) < 2:
        return 0.0
    
    mean = np.mean(values)
    if mean == 0:
        return 0.0
    
    std = np.std(values, ddof=1)
    cv = (std / mean) * 100
    
    return float(cv)


def compute_glucose_trends(history: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute trend metrics from glucose history.
    
    Args:
        history: List of dictionaries with 'bg' key containing glucose values
        
    Returns:
        Dictionary with computed trend metrics:
        - avg_bg: Average blood glucose
        - tir: Time in range (70-180 mg/dL) percentage
        - tbr: Time below range (<70 mg/dL) percentage
        - tar: Time above range (>180 mg/dL) percentage
        - trend: 'rising', 'stable', or 'falling'
        - variability: Coefficient of variation percentage
    """
    # Extract BG values from history
    bg_values = [d["bg"] for d in history if d.get("bg") is not None]
    
    if not bg_values:
        return {
            "avg_bg": 0.0,
            "tir": 0.0,
            "tbr": 0.0,
            "tar": 0.0,
            "trend": "stable",
            "variability": 0.0
        }
    
    # Compute average BG
    avg_bg = np.mean(bg_values)
    
    # Compute time in range percentages
    n = len(bg_values)
    tir = sum(70 <= bg <= 180 for bg in bg_values) / n * 100
    tbr = sum(bg < 70 for bg in bg_values) / n * 100
    tar = sum(bg > 180 for bg in bg_values) / n * 100
    
    # Compute trend direction
    slope = compute_slope(bg_values)
    if slope > 2:
        trend = "rising"
    elif slope < -2:
        trend = "falling"
    else:
        trend = "stable"
    
    # Compute variability
    variability = compute_variability(bg_values)
    
    return {
        "avg_bg": float(avg_bg),
        "tir": float(tir),
        "tbr": float(tbr),
        "tar": float(tar),
        "trend": trend,
        "variability": float(variability)
    }


def generate_meal_prompt_context(trends: dict[str, Any], context: Any) -> str:
    """
    Generate prompt context for meal suggestions.
    
    Args:
        trends: Computed trend metrics from compute_glucose_trends
        context: SharedContext instance with current patient data
        
    Returns:
        Formatted string with glucose context for LLM prompt
    """
    return f"""
Current Glucose Context:
- Average blood glucose over the period: {trends['avg_bg']:.0f} mg/dL
- Time in range (70-180 mg/dL): {trends['tir']:.1f}%
- Time below range (<70 mg/dL): {trends['tbr']:.1f}%
- Time above range (>180 mg/dL): {trends['tar']:.1f}%
- Current glucose trend: {trends['trend']}
- Glucose variability: {trends['variability']:.1f}%
- Current insulin on board: {context.iob:.2f} U
- Time in range (24h): {context.time_in_range_24h:.1f}%

Provide a meal suggestion for tomorrow based on these trends.
Consider:
1. If TAR is high (>25%): Suggest lower carb, higher protein meals
2. If TBR is high (>10%): Suggest having carbs available, denser meals
3. If avg BG is high: Suggest timing meals with medication
4. If variability is high: Suggest consistent meal timing
"""


def get_fallback_meal_suggestion(trends: dict[str, Any]) -> str:
    """
    Simple rule-based fallback if LLM fails.
    Provides a three-meal diet plan.
    
    Args:
        trends: Computed trend metrics
        
    Returns:
        Three-meal diet suggestion string
    """
    suggestions = []
    
    # Base meal timing
    meal_plan = """
📋 Three-Meal Diet Plan (Based on Your Glucose Trends)

🌅 **Breakfast (7:00 - 8:00 AM)**
"""
    
    # Add breakfast suggestion based on trends
    if trends['tar'] > 25:
        meal_plan += """
- Carbohydrates: 25-35g
- Suggestions: Eggs with whole grain toast, oatmeal with nuts, Greek yogurt
- Tip: Consider bolusing 15-20 minutes before eating"""
    elif trends['tbr'] > 10:
        meal_plan += """
- Carbohydrates: 40-50g
- Suggestions: Fruit with cereal, banana with peanut butter, orange juice (if needed for lows)
- Tip: Have quick-acting carbs available"""
    else:
        meal_plan += """
- Carbohydrates: 30-45g
- Suggestions: Whole grain toast with eggs, oatmeal with berries, smoothie with protein
- Tip: Pair carbs with protein for stable glucose"""

    meal_plan += """

🍽️ **Lunch (12:00 - 1:00 PM)**
"""
    
    # Add lunch suggestion based on trends
    if trends['tar'] > 25:
        meal_plan += """
- Carbohydrates: 30-40g
- Suggestions: Grilled chicken salad with quinoa, turkey wrap with vegetables, fish with steamed veggies
- Tip: Focus on protein and fiber to manage glucose"""
    elif trends['tbr'] > 10:
        meal_plan += """
- Carbohydrates: 45-60g
- Suggestions: Pasta with lean protein, rice with beans, sandwich with sides
- Tip: Monitor glucose closely after lunch"""
    else:
        meal_plan += """
- Carbohydrates: 40-50g
- Suggestions: Chicken with rice and vegetables, lentil soup with bread, tuna salad wrap
- Tip: Include vegetables for fiber"""

    meal_plan += """

🌙 **Dinner (6:00 - 7:30 PM)**
"""
    
    # Add dinner suggestion based on trends
    if trends['tar'] > 25:
        meal_plan += """
- Carbohydrates: 25-35g
- Suggestions: Grilled fish with roasted vegetables, chicken breast with salad, tofu stir-fry
- Tip: Lighter dinner to manage overnight glucose"""
    elif trends['tbr'] > 10:
        meal_plan += """
- Carbohydrates: 45-55g
- Suggestions: Pasta with meat sauce, rice with curry, pizza (small portion)
- Tip: Consider adjusting insulin timing"""
    else:
        meal_plan += """
- Carbohydrates: 35-45g
- Suggestions: Lean protein with vegetables, soup with bread, grilled chicken with potatoes
- Tip: Finish eating at least 2-3 hours before bedtime"""

    # Add trend-based precautions
    meal_plan += """

⚠️ **Precautions:**
"""
    
    if trends['tir'] < 50:
        suggestions.append("Focus on consistent carbohydrate intake to improve time in range.")
    elif trends['tar'] > 25:
        suggestions.append("Consider lower-carb options to manage high glucose.")
    elif trends['tbr'] > 10:
        suggestions.append("Have quick-acting carbs available in case of lows.")
    else:
        suggestions.append("Your glucose is well managed! Maintain current habits.")
    
    # Add trend-based suggestions
    if trends['trend'] == "rising":
        suggestions.append("Consider having smaller, more frequent meals to manage rising glucose.")
    elif trends['trend'] == "falling":
        suggestions.append("Be mindful of potential lows, especially after meals.")
    
    # Add variability suggestions
    if trends['variability'] > 30:
        suggestions.append("High variability detected - try to keep meal times consistent.")
    
    meal_plan += "\n".join(f"- {s}" for s in suggestions)
    
    return meal_plan
