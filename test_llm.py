from src.llm.lifestyle_agent import LLMLifestyleAgent
from src.shared.context import SharedContext

def test_lifestyle_agent_parsing():
    agent = LLMLifestyleAgent()
    context = SharedContext()
    
    text = "will eat 4 slices of bread in 30 minutes"
    print(f"--- Sending text to LLMLifestyleAgent: '{text}' ---")
    
    # Process the input (this will trigger the print statement)
    response = agent.process_user_input(text, context)
    
    print("\n--- Final SharedContext Values ---")
    print(f"Planned Meal CHO: {context.planned_meal_cho}")
    print(f"Planned Meal GI: {context.planned_meal_gi}")
    print(f"Planned Meal Time (min): {context.planned_meal_time}")
    print(f"Recommendation from LLM Response: {response.recommendation}")

if __name__ == "__main__":
    test_lifestyle_agent_parsing()
