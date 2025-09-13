from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from typing import Dict, Any
import json

class QuestGenerator:
    def __init__(self, groq_api_key: str):
        self.llm = ChatGroq(
            api_key=groq_api_key,
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            max_retries=2
        )
        self.parser = JsonOutputParser()
        
    def generate_quest(self, quest_type: str, difficulty: str) -> Dict[str, Any]:
        """Generate a SQL quest with story, table, and question"""
        
        prompt_templates = {
            "SELECT": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest for SELECT statements with the following requirements:

1. Create an interesting story scenario that requires using SELECT
2. Provide a table schema with sample data
3. Ask a specific question that can be answered with a SELECT query
4. Provide the correct SQL answer
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about why we need this SQL query",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["value1", "value2", "value3"], ["value4", "value5", "value6"]]}},
"question": "What SQL query would you write to...?",
"correct_answer": "SELECT ... FROM ...",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: Fantasy kingdom, space adventure, detective mystery, merchant guild, magical academy, etc.""",

            "WHERE": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest for WHERE clauses with the following requirements:

1. Create an interesting story scenario that requires filtering data with WHERE
2. Provide a table schema with sample data
3. Ask a specific question that requires WHERE conditions
4. Provide the correct SQL answer with WHERE clause
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about filtering specific data",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["value1", "value2", "value3"], ["value4", "value5", "value6"]]}},
"question": "What SQL query would you write to find...?",
"correct_answer": "SELECT ... FROM ... WHERE ...",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: Treasure hunting, monster hunting, inventory management, character selection, etc.""",

            "INSERT": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest for INSERT statements with the following requirements:

1. Create an interesting story scenario that requires adding new data
2. Provide a table schema 
3. Ask to insert specific new records
4. Provide the correct SQL INSERT statement
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about adding new information",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["existing1", "existing2", "existing3"]]}},
"question": "What SQL query would you write to add...?",
"correct_answer": "INSERT INTO table_name (col1, col2, col3) VALUES (...)",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: New character registration, adding items to inventory, recording achievements, etc.""",

            "UPDATE": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest for UPDATE statements with the following requirements:

1. Create an interesting story scenario that requires modifying existing data
2. Provide a table schema with data that needs updating
3. Ask to update specific records based on conditions
4. Provide the correct SQL UPDATE statement
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about updating information",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["value1", "value2", "value3"], ["value4", "value5", "value6"]]}},
"question": "What SQL query would you write to update...?",
"correct_answer": "UPDATE table_name SET ... WHERE ...",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: Leveling up characters, updating quest status, changing prices, etc.""",

            "KEY": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest about PRIMARY KEYS and FOREIGN KEYS with the following requirements:

1. Create an interesting story scenario explaining keys
2. Provide related table schemas showing key relationships
3. Ask about creating tables with proper keys or querying with joins
4. Provide the correct SQL answer
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about relationships between data",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["value1", "value2", "value3"]]}},
"question": "What SQL would you use to...?",
"correct_answer": "CREATE TABLE ... PRIMARY KEY ... FOREIGN KEY ...",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: Character relationships, item ownership, quest assignments, etc.""",

            "UNIQUENESS": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest about UNIQUE constraints and handling duplicates with the following requirements:

1. Create an interesting story scenario about unique data
2. Provide a table schema where uniqueness matters
3. Ask about ensuring data uniqueness or removing duplicates
4. Provide the correct SQL answer
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about unique information",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["value1", "value2", "value3"], ["value4", "value5", "value6"]]}},
"question": "What SQL query would ensure...?",
"correct_answer": "SELECT DISTINCT ... / ALTER TABLE ... ADD CONSTRAINT ...",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: Unique magical items, one-of-a-kind spells, duplicate entries, etc.""",

            "JOIN": """You are a SQL Quest Master creating an engaging learning experience.

Generate a {difficulty} level SQL quest for JOIN operations with the following requirements:

1. Create an interesting story scenario that requires combining data from multiple tables
2. Provide multiple related table schemas with sample data
3. Ask a question that requires JOIN to answer
4. Provide the correct SQL JOIN query
5. Make it fantasy/adventure themed when possible

Return JSON format:
{{"story": "An engaging story about combining information from different sources",
"table_schema": {{"table_name": "table_name", "columns": ["col1", "col2", "col3"], "sample_data": [["value1", "value2", "value3"], ["value4", "value5", "value6"]]}},
"additional_tables": [{{"table_name": "table2_name", "columns": ["col4", "col5", "col6"], "sample_data": [["value7", "value8", "value9"], ["value10", "value11", "value12"]]}}],
"question": "What SQL query would combine...?",
"correct_answer": "SELECT ... FROM table1 JOIN table2 ON ...",
"hints": ["hint1", "hint2"],
"difficulty": "{difficulty}"}}

Story themes: Character-party relationships, item crafting, quest logs, etc.
Do NOT include any extra text outside the JSON"""
        }
        
        template = prompt_templates.get(quest_type, prompt_templates["SELECT"])
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a creative SQL Quest Master who generates engaging story-based SQL learning experiences."),
            ("human", template.format(difficulty=difficulty, quest_type=quest_type))
        ])
        
        chain = prompt | self.llm | self.parser
        
        try:
            # Run the LLM and get the raw output
            raw_result = (prompt | self.llm).invoke({})
            print("Raw LLM output:", raw_result)
            # Now parse
            result = self.parser.invoke(raw_result)
            print("Parsed LLM result:", result)
            return result
        except Exception as e:
            print(f"LLM or parser error: {e}")
            return self.get_fallback_quest(quest_type, difficulty)
    
    def get_fallback_quest(self, quest_type: str, difficulty: str) -> Dict[str, Any]:
        """Fallback quests in case LLM generation fails"""
        
        fallback_quests = {
            "SELECT": {
                "story": "In the mystical Academy of Data Arts, young apprentice Luna needs to find all students who have mastered the Elemental Magic spell. The academy's student records contain vital information about each student's magical achievements.",
                "table_schema": {
                    "table_name": "students",
                    "columns": ["student_name", "age", "magical_specialty", "spell_mastery"],
                    "sample_data": [
                        ["Luna Starweaver", 16, "Elemental Magic", "Mastered"],
                        ["Kai Shadowbend", 17, "Shadow Arts", "Learning"],
                        ["Aria Windwhisper", 15, "Elemental Magic", "Mastered"],
                        ["Zane Frostborn", 18, "Ice Magic", "Expert"]
                    ]
                },
                "question": "How would you find all students who have mastered Elemental Magic?",
                "correct_answer": "SELECT student_name, age FROM students WHERE magical_specialty = 'Elemental Magic' AND spell_mastery = 'Mastered';",
                "hints": ["Use SELECT to choose specific columns", "Use WHERE to filter for specific conditions"],
                "difficulty": difficulty
            },
            
            "WHERE": {
                "story": "The Royal Adventurer's Guild needs to identify qualified adventurers for a dangerous dragon-slaying quest. They must find warriors who are at least level 15 and have combat experience with dragons.",
                "table_schema": {
                    "table_name": "adventurers",
                    "columns": ["name", "class", "level", "dragon_combat_exp"],
                    "sample_data": [
                        ["Thorin Ironforge", "Warrior", 18, "Yes"],
                        ["Elara Moonbow", "Ranger", 12, "No"],
                        ["Gareth Stormblade", "Warrior", 20, "Yes"],
                        ["Lila Shadowstep", "Rogue", 16, "Yes"]
                    ]
                },
                "question": "How would you find all warriors who are level 15 or higher and have dragon combat experience?",
                "correct_answer": "SELECT name, level FROM adventurers WHERE class = 'Warrior' AND level >= 15 AND dragon_combat_exp = 'Yes';",
                "hints": ["Use WHERE to filter multiple conditions", "Use AND to combine conditions"],
                "difficulty": difficulty
            },
            
            "INSERT": {
                "story": "The Grand Library of Alexandria has acquired new ancient scrolls that need to be catalogued in their database. The librarians need to add these precious artifacts to their collection records.",
                "table_schema": {
                    "table_name": "scrolls",
                    "columns": ["scroll_title", "author", "year_written", "subject"],
                    "sample_data": [
                        ["Scroll of Eternal Wisdom", "Master Zhang", 500, "Philosophy"],
                        ["Tome of Magical Creatures", "Elara the Wise", 750, "Bestiary"]
                    ]
                },
                "question": "How would you add a new scroll titled 'Ancient Dragon Lore' written by 'Scholar Chen' in the year 1200 about 'Dragons'?",
                "correct_answer": "INSERT INTO scrolls (scroll_title, author, year_written, subject) VALUES ('Ancient Dragon Lore', 'Scholar Chen', 1200, 'Dragons');",
                "hints": ["Use INSERT INTO to add new data", "Specify column names and values"],
                "difficulty": difficulty
            },
            
            "UPDATE": {
                "story": "The King's Royal Blacksmith has decided to upgrade all iron swords to steel swords in the kingdom's armory. The armory database needs to be updated to reflect this improvement.",
                "table_schema": {
                    "table_name": "armory",
                    "columns": ["weapon_name", "material", "damage_rating", "quantity"],
                    "sample_data": [
                        ["Iron Sword", "Iron", 50, 100],
                        ["Steel Shield", "Steel", 75, 25],
                        ["Iron Spear", "Iron", 45, 60],
                        ["Iron Dagger", "Iron", 35, 80]
                    ]
                },
                "question": "How would you update all iron swords to become steel swords and increase their damage rating to 70?",
                "correct_answer": "UPDATE armory SET material = 'Steel', damage_rating = 70 WHERE weapon_name = 'Iron Sword';",
                "hints": ["Use UPDATE to modify existing data", "Use SET to specify new values", "Use WHERE to target specific records"],
                "difficulty": difficulty
            },
            
            "KEY": {
                "story": "The Interdimensional Portal Authority needs to create a database to track travelers between dimensions. Each traveler needs a unique ID, and their portal usage must be properly linked to their records.",
                "table_schema": {
                    "table_name": "travelers",
                    "columns": ["traveler_id", "name", "home_dimension", "portal_id"],
                    "sample_data": [
                        [1, "Dr. Who", "Gallifrey", 101],
                        [2, "Marty McFly", "Earth-1985", 102],
                        [3, "Rick Sanchez", "Earth-C137", 103]
                    ]
                },
                "question": "How would you create the travelers table with traveler_id as the primary key?",
                "correct_answer": "CREATE TABLE travelers (traveler_id INT PRIMARY KEY, name VARCHAR(100), home_dimension VARCHAR(100), portal_id INT);",
                "hints": ["Use PRIMARY KEY for unique identification", "Choose appropriate data types"],
                "difficulty": difficulty
            },
            
            "UNIQUENESS": {
                "story": "The Magical Artifacts Museum needs to ensure that each artifact in their collection is truly unique and there are no duplicate entries in their catalog. The curator wants to identify any accidental duplicates.",
                "table_schema": {
                    "table_name": "artifacts",
                    "columns": ["artifact_name", "origin", "magical_power", "acquisition_year"],
                    "sample_data": [
                        ["Crystal of Eternal Light", "Atlantis", "Healing", 1500],
                        ["Shadow Dagger", "Shadow Realm", "Stealth", 1200],
                        ["Crystal of Eternal Light", "Atlantis", "Healing", 1500],
                        ["Phoenix Feather", "Mount Pyrrhus", "Rebirth", 800]
                    ]
                },
                "question": "How would you find the unique artifacts, removing any duplicates from the result?",
                "correct_answer": "SELECT DISTINCT artifact_name, origin, magical_power, acquisition_year FROM artifacts;",
                "hints": ["Use DISTINCT to remove duplicates", "Consider which columns define uniqueness"],
                "difficulty": difficulty
            },
            
            "JOIN": {
                "story": "The Galactic Alliance needs to match spaceship pilots with their assigned missions. The information is split between two databases - pilot records and mission assignments. They need to see which pilots are assigned to which missions.",
                "table_schema": {
                    "table_name": "pilots",
                    "columns": ["pilot_id", "pilot_name", "specialty", "experience_years"],
                    "sample_data": [
                        [1, "Captain Nova", "Combat", 8],
                        [2, "Pilot Stella", "Exploration", 5],
                        [3, "Commander Orion", "Diplomatic", 12]
                    ]
                },
                "additional_tables": [{
                    "table_name": "missions",
                    "columns": ["mission_id", "pilot_id", "mission_name", "destination"],
                    "sample_data": [
                        [101, 1, "Operation Starfall", "Mars"],
                        [102, 3, "Peace Treaty", "Venus"],
                        [103, 1, "Rescue Operation", "Jupiter Station"]
                    ]
                }],
                "question": "How would you combine the pilot and mission information to show each pilot's name with their assigned mission names?",
                "correct_answer": "SELECT p.pilot_name, m.mission_name FROM pilots p JOIN missions m ON p.pilot_id = m.pilot_id;",
                "hints": ["Use JOIN to combine tables", "Match related columns between tables"],
                "difficulty": difficulty
            }
        }
        
        return fallback_quests.get(quest_type, fallback_quests["SELECT"])