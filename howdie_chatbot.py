"""
Howdie Chatbot - Enterprise Edition with Memory, Sentiment, and Ordering
Extended version with sophisticated memory (conversation summarization), 
sentiment analysis, and a full ordering system.
"""
import json
import re
import os
from typing import Dict, List, Optional, Any, Tuple
from rapidfuzz import fuzz, process
from openai import OpenAI
import torch
from transformers import pipeline
from getpass import getpass

def load_menu_from_file(filepath: str = "HH_dev_menu.json"):
    """Load menu from a local JSON file."""
    try:
        with open(filepath, 'r') as f:
            menu_data = json.load(f)
        print(f"Menu loaded successfully from {filepath}")
        return menu_data
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Please make sure the file is in the current directory.")
        return None
    except json.JSONDecodeError:
        print(f"Error: {filepath} is not valid JSON.")
        return None
menu_file = "HH_dev_menu.json"
menu_data = load_menu_from_file(menu_file)

if menu_data is None:
    menu_file = input("Enter the path to your HH_dev_menu.json file: ")
    menu_data = load_menu_from_file(menu_file)
    if menu_data is None:
        raise Exception("Could not load menu file. Please check the path and try again.")
def extract_item_name(desc: str) -> str:
    match = re.search(r'^(.*?)\s+is a type', desc)
    return match.group(1).strip() if match else ""

def extract_category(desc: str) -> str:
    """Extract the first word after 'is a type of' as the category."""
    match = re.search(r'is a type of\s+(\w+)', desc)
    return match.group(1).strip() if match else ""

def extract_synonyms(desc: str) -> List[str]:
    synonyms = []
    matches = re.findall(r'Also known as\s+([^\.]+)', desc)
    for m in matches:
        parts = re.split(r',|\s+and\s+', m)
        synonyms.extend([p.strip() for p in parts if p.strip()])
    return synonyms

def extract_sizes_and_prices(desc: str) -> Dict[str, Dict[str, float]]:
    size_price = {}
    lines = desc.split('\n')
    for line in lines:
        m = re.search(r'(small|medium|large|regular|8 pieces|9 inches|6X12|2 liter bottle|20 ounce bottle)\s*[:\-]?\s*([^\($]*?)\s*\(\$(\d+\.?\d*)\)', line, re.IGNORECASE)
        if m:
            size = m.group(1).strip().lower()
            crust_part = m.group(2).strip().lower()
            price = float(m.group(3))
            crust = 'regular'
            if 'thin' in crust_part:
                crust = 'thin'
            elif 'stuffed' in crust_part:
                crust = 'stuffed'
            elif 'regular' in crust_part or crust_part == '' or crust_part == 'regular crust':
                crust = 'regular'
            else:
                crust = crust_part.replace('crust', '').strip()
                if not crust:
                    crust = 'regular'
            if size not in size_price:
                size_price[size] = {}
            size_price[size][crust] = price
        else:
            m2 = re.search(r'(regular|large|8 pieces|9 inches|6X12|2 liter bottle|20 ounce bottle)\s+for\s+\(\$(\d+\.?\d*)\)', line, re.IGNORECASE)
            if m2:
                size = m2.group(1).strip().lower()
                price = float(m2.group(2))
                if size not in size_price:
                    size_price[size] = {}
                size_price[size]['regular'] = price
    return size_price

def extract_default_toppings(desc: str) -> List[str]:
    start = desc.find('has included toppings (default toppings):')
    if start == -1:
        return []
    end = desc.find('**Customization Options**', start)
    if end == -1:
        end = len(desc)
    toppings_section = desc[start:end]
    raw = toppings_section.replace('has included toppings (default toppings):', '').strip()
    raw = re.sub(r'\s*-\s*also referred[^,\n]*', '', raw)
    parts = re.split(r'[,\n]', raw)
    toppings = []
    for p in parts:
        p = p.strip()
        if p and not p.startswith('*') and not p.startswith('**'):
            p = re.sub(r'\s*\([^)]*\)', '', p).strip()
            if p:
                toppings.append(p)
    return toppings

def extract_customization_options(desc: str) -> Dict[str, Any]:
    return {"note": "Additional toppings and modifications are available at extra cost."}

items = menu_data['data']['items']
parsed_items = []

for idx, item in enumerate(items):
    desc = item['description']
    name = extract_item_name(desc)
    category = extract_category(desc)
    synonyms = extract_synonyms(desc)
    sizes_prices = extract_sizes_and_prices(desc)
    default_toppings = extract_default_toppings(desc)
    customization = extract_customization_options(desc)

    parsed_item = {
        'id': idx,
        'name': name,
        'category': category,
        'synonyms': synonyms,
        'sizes_prices': sizes_prices,
        'default_toppings': default_toppings,
        'customization_note': customization['note'],
        'raw_description': desc
    }
    parsed_items.append(parsed_item)

items_by_name = {item['name']: item for item in parsed_items}
synonym_to_name = {}
for item in parsed_items:
    for syn in item['synonyms']:
        synonym_to_name[syn.lower()] = item['name']
    synonym_to_name[item['name'].lower()] = item['name']

categories = sorted(set(item['category'] for item in parsed_items if item['category']))

print(f"Loaded {len(parsed_items)} items in {len(categories)} categories.")
print("Categories found:", categories)

search_choices = []
search_map = []
for item in parsed_items:
    search_choices.append(item['name'])
    search_map.append(item['name'])
    for syn in item['synonyms']:
        search_choices.append(syn)
        search_map.append(item['name'])

def fuzzy_search(query: str, limit: int = 5) -> List[Tuple[str, float]]:
    results = process.extract(query, search_choices, scorer=fuzz.WRatio, limit=limit)
    return [(search_map[search_choices.index(r[0])], r[1]) for r in results]

print("Loading sentiment analysis model...")
try:
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=0 if torch.cuda.is_available() else -1
    )
    print("Sentiment model loaded.")
except Exception as e:
    print(f"Error loading sentiment model: {e}")
    print("Continuing without sentiment analysis...")
    sentiment_pipeline = None

def analyze_sentiment(text: str) -> Dict[str, Any]:
    """
    Returns sentiment label (POSITIVE/NEGATIVE) and score.
    If sentiment pipeline is not available, returns neutral sentiment.
    """
    if sentiment_pipeline is None:
        return {"label": "NEUTRAL", "score": 0.5}
    
    try:
        result = sentiment_pipeline(text)[0]
        return {
            "label": result['label'],
            "score": result['score']
        }
    except Exception as e:
        print(f"Sentiment analysis failed: {e}")
        return {"label": "NEUTRAL", "score": 0.5}

class OrderManager:
    def __init__(self):
        self.items = [] 
        self.total = 0.0

    def add_item(self, item_name: str, size: str = None, crust: str = None, toppings: List[str] = None, quantity: int = 1) -> Dict[str, Any]:
        """Add an item to order. Validates existence and returns result."""
        item = items_by_name.get(item_name)
        if not item:
            matches = fuzzy_search(item_name, limit=1)
            if matches and matches[0][1] > 70:
                item_name = matches[0][0]
                item = items_by_name[item_name]
            else:
                return {"success": False, "message": f"Item '{item_name}' not found."}
        sizes = item['sizes_prices']
        if size and size not in sizes:
            return {"success": False, "message": f"Size '{size}' not available for {item_name}. Available sizes: {list(sizes.keys())}"}
        if not size:
            size = list(sizes.keys())[0]
        crust_options = sizes.get(size, {})
        if crust and crust not in crust_options:
            return {"success": False, "message": f"Crust '{crust}' not available for {size} {item_name}. Available: {list(crust_options.keys())}"}
        if not crust:
            crust = 'regular' if 'regular' in crust_options else list(crust_options.keys())[0]
        price = crust_options.get(crust, 0.0)
        order_item = {
            "name": item_name,
            "size": size,
            "crust": crust,
            "toppings": toppings or [],
            "quantity": quantity,
            "unit_price": price,
            "total_price": price * quantity
        }
        self.items.append(order_item)
        self.total += order_item["total_price"]
        return {"success": True, "message": f"Added {quantity} x {item_name} ({size}, {crust}) to your order.", "item": order_item}

    def remove_item(self, index: int = -1, name: str = None) -> Dict[str, Any]:
        """Remove item by index or name (first match)."""
        if index >= 0 and index < len(self.items):
            removed = self.items.pop(index)
            self.total -= removed["total_price"]
            return {"success": True, "message": f"Removed {removed['name']} from order."}
        elif name:
            for i, item in enumerate(self.items):
                if item['name'].lower() == name.lower():
                    removed = self.items.pop(i)
                    self.total -= removed["total_price"]
                    return {"success": True, "message": f"Removed {removed['name']} from order."}
            return {"success": False, "message": f"No item named '{name}' in order."}
        else:
            return {"success": False, "message": "Specify item to remove."}

    def modify_item(self, index: int, **updates) -> Dict[str, Any]:
        """Modify an item (size, crust, toppings, quantity)."""
        if index < 0 or index >= len(self.items):
            return {"success": False, "message": "Invalid item index."}
        item = self.items[index]
        old_total = item["total_price"]
        if "quantity" in updates:
            item["quantity"] = updates["quantity"]
        if "size" in updates or "crust" in updates:
            name = item["name"]
            menu_item = items_by_name[name]
            size = updates.get("size", item["size"])
            crust = updates.get("crust", item["crust"])
            crust_options = menu_item['sizes_prices'].get(size, {})
            if crust not in crust_options:
                return {"success": False, "message": f"Invalid crust for {size} {name}."}
            item["unit_price"] = crust_options[crust]
            item["size"] = size
            item["crust"] = crust
        if "toppings" in updates:
            item["toppings"] = updates["toppings"]
        item["total_price"] = item["unit_price"] * item["quantity"]
        self.total += (item["total_price"] - old_total)
        return {"success": True, "message": "Item updated.", "item": item}

    def clear_order(self):
        self.items = []
        self.total = 0.0
        return {"success": True, "message": "Order cleared."}

    def get_summary(self) -> Dict[str, Any]:
        return {
            "items": self.items,
            "total": round(self.total, 2),
            "item_count": len(self.items)
        }
order_manager = OrderManager()

def get_all_categories() -> List[str]:
    return categories

def get_items_by_category(category: str) -> List[Dict[str, Any]]:
    category_lower = category.lower()
    results = []
    for item in parsed_items:
        if item['category'].lower() == category_lower:
            results.append({
                'name': item['name'],
                'sizes': list(item['sizes_prices'].keys()),
                'default_toppings_count': len(item['default_toppings'])
            })
    return results

def get_item_details(item_name: str) -> Optional[Dict[str, Any]]:
    if item_name in items_by_name:
        item = items_by_name[item_name]
    else:
        matches = fuzzy_search(item_name, limit=1)
        if not matches or matches[0][1] < 70:
            return None
        item = items_by_name[matches[0][0]]
    details = {
        'name': item['name'],
        'category': item['category'],
        'sizes': [],
        'default_toppings': item['default_toppings'],
        'customization': item['customization_note']
    }
    for size, crusts in item['sizes_prices'].items():
        size_info = {'size': size, 'crusts': []}
        for crust, price in crusts.items():
            size_info['crusts'].append({'type': crust, 'price': price})
        details['sizes'].append(size_info)
    return details

def search_items(query: str) -> List[Dict[str, Any]]:
    matches = fuzzy_search(query, limit=5)
    results = []
    for name, score in matches:
        item = items_by_name[name]
        results.append({
            'name': name,
            'category': item['category'],
            'relevance': score
        })
    return results

def list_crust_options() -> List[str]:
    crusts = set()
    for item in parsed_items:
        for size, crusts_dict in item['sizes_prices'].items():
            for crust in crusts_dict.keys():
                crusts.add(crust)
    return sorted(crusts)

def list_topping_options() -> Dict[str, List[str]]:
    return {
        "meats": ["anchovy", "bacon", "beef", "breaded chicken", "classic cupped pepperoni", "ham", "meatballs", "pepperoni", "italian sausage", "steak"],
        "veggies": ["black olive", "fresh mushroom", "green pepper", "jalapeno", "mild pepper", "pineapple", "red onion", "tomato"],
        "cheeses": ["mozzarella", "cheddar", "feta", "asiago", "parmesan", "3 cheese blend"],
        "sauces": ["pizza sauce", "bbq sauce", "buffalo sauce", "ranch dressing", "hot honey drizzle"]
    }
def add_to_order(item_name: str, size: str = None, crust: str = None, toppings: List[str] = None, quantity: int = 1) -> Dict[str, Any]:
    """Add a menu item to the current order."""
    return order_manager.add_item(item_name, size, crust, toppings, quantity)

def remove_from_order(item_identifier: str = None, index: int = None) -> Dict[str, Any]:
    """Remove an item from order by name or index."""
    if index is not None:
        return order_manager.remove_item(index=index)
    elif item_identifier:
        return order_manager.remove_item(name=item_identifier)
    else:
        return {"success": False, "message": "Specify item name or index to remove."}

def modify_order_item(index: int, **updates) -> Dict[str, Any]:
    """Modify an existing order item."""
    return order_manager.modify_item(index, **updates)

def get_order_summary() -> Dict[str, Any]:
    """Get summary of current order."""
    return order_manager.get_summary()

def checkout() -> Dict[str, Any]:
    """Finalize order (simulate checkout)."""
    summary = order_manager.get_summary()
    if summary['item_count'] == 0:
        return {"success": False, "message": "Your order is empty."}
    order_manager.clear_order()
    return {"success": True, "message": "Thank you for your order! It has been placed.", "order": summary}
class HowdieChatbot:
    def __init__(self, client, system_prompt, functions, tool_functions):
        self.client = client
        self.system_prompt = system_prompt
        self.functions = functions
        self.tool_functions = tool_functions
        self.messages = [{"role": "system", "content": system_prompt}]
        self.greeted = False
        self.conversation_summary = "" 
        self.max_history = 10  

    def _summarize_old_messages(self):
        """Use LLM to summarize messages beyond max_history."""
        if len(self.messages) <= self.max_history + 1: 
            return
        to_summarize = self.messages[1:-self.max_history]  
        if not to_summarize:
            return
        summary_prompt = "Summarize the following conversation concisely:\n"
        for msg in to_summarize:
            role = msg['role']
            content = msg.get('content', '')
            if content:
                summary_prompt += f"{role}: {content}\n"
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": summary_prompt}],
                max_tokens=150
            )
            summary = response.choices[0].message.content.strip()
            self.conversation_summary = summary
            self.messages = [self.messages[0]] + [{"role": "system", "content": f"Previous conversation summary: {summary}"}] + self.messages[-self.max_history:]
        except Exception as e:
            print(f"Summarization failed: {e}")

    def _call_openai(self, user_message: str) -> str:
        sentiment = analyze_sentiment(user_message)
        adjusted_system = self.system_prompt
        if sentiment['label'] == 'NEGATIVE' and sentiment['score'] > 0.8:
            adjusted_system += " The user seems upset. Respond with extra empathy and patience."
        elif sentiment['label'] == 'POSITIVE' and sentiment['score'] > 0.8:
            adjusted_system += " The user is in a good mood. Match their positive tone."
        temp_messages = [{"role": "system", "content": adjusted_system}] + self.messages[1:] + [{"role": "user", "content": user_message}]

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=temp_messages,
            functions=self.functions,
            function_call="auto"
        )

        message = response.choices[0].message

        while message.function_call:
            function_name = message.function_call.name
            arguments = json.loads(message.function_call.arguments)

            func = self.tool_functions.get(function_name)
            if not func:
                result = f"Error: Unknown function {function_name}"
            else:
                try:
                    result = func(**arguments)
                except Exception as e:
                    result = f"Error executing function: {str(e)}"
            self.messages.append({
                "role": "assistant",
                "content": None,
                "function_call": {
                    "name": function_name,
                    "arguments": message.function_call.arguments
                }
            })
            self.messages.append({
                "role": "function",
                "name": function_name,
                "content": json.dumps(result)
            })
            temp_messages = [{"role": "system", "content": adjusted_system}] + self.messages[1:] + [{"role": "user", "content": user_message}]
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=temp_messages,
                functions=self.functions,
                function_call="auto"
            )
            message = response.choices[0].message
        self.messages.append({"role": "assistant", "content": message.content})
        self._summarize_old_messages()

        return message.content

    def chat(self, user_input: str) -> str:
        if not self.greeted and user_input.strip():
            self.greeted = True
            greeting = "Hi there! Welcome to Howdie. How can I help you today?\n"
            response = self._call_openai(user_input)
            return greeting + response
        else:
            return self._call_openai(user_input)
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    api_key = getpass("Enter your OpenAI API key: ")

client = OpenAI(api_key=api_key)
system_prompt = """
You are Howdie, a friendly and helpful assistant for Hungry Howie's Restaurant.
You help customers with menu information, answer questions about items, and assist with ordering.

You have access to the following tools:
- Menu tools: get_all_categories, get_items_by_category, get_item_details, search_items, list_crust_options, list_topping_options
- Ordering tools: add_to_order, remove_from_order, modify_order_item, get_order_summary, checkout

Always use these tools when answering menu-related questions. Never invent menu items or prices.
When helping with ordering, ask for necessary details (size, crust, toppings) if not provided.
Keep responses conversational and friendly. If the user seems upset (sentiment analysis will adjust your tone), be extra patient.
If asked about non-menu topics, politely redirect to menu/ordering.
"""
functions = [
    {
        "name": "get_all_categories",
        "description": "Get a list of all menu categories.",
        "parameters": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "get_items_by_category",
        "description": "Get a list of items in a specific category.",
        "parameters": {
            "type": "object",
            "properties": {"category": {"type": "string"}},
            "required": ["category"]
        }
    },
    {
        "name": "get_item_details",
        "description": "Get full details for a specific menu item by name.",
        "parameters": {
            "type": "object",
            "properties": {"item_name": {"type": "string"}},
            "required": ["item_name"]
        }
    },
    {
        "name": "search_items",
        "description": "Search for menu items using a natural language query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "list_crust_options",
        "description": "List all available crust types.",
        "parameters": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "list_topping_options",
        "description": "List available toppings grouped by category.",
        "parameters": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "add_to_order",
        "description": "Add an item to the current order. If size or crust not provided, you may ask the user.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_name": {"type": "string", "description": "Name of the menu item."},
                "size": {"type": "string", "description": "Size (small, medium, large, etc.)"},
                "crust": {"type": "string", "description": "Crust type (e.g., regular, thin, stuffed)."},
                "toppings": {"type": "array", "items": {"type": "string"}, "description": "List of extra toppings."},
                "quantity": {"type": "integer", "description": "Quantity (default 1)."}
            },
            "required": ["item_name"]
        }
    },
    {
        "name": "remove_from_order",
        "description": "Remove an item from the order by name or index.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_identifier": {"type": "string", "description": "Item name to remove."},
                "index": {"type": "integer", "description": "Index of item in order (0-based)."}
            }
        }
    },
    {
        "name": "modify_order_item",
        "description": "Modify an existing order item (size, crust, toppings, quantity).",
        "parameters": {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "description": "Index of item to modify."},
                "size": {"type": "string"},
                "crust": {"type": "string"},
                "toppings": {"type": "array", "items": {"type": "string"}},
                "quantity": {"type": "integer"}
            },
            "required": ["index"]
        }
    },
    {
        "name": "get_order_summary",
        "description": "Get a summary of the current order.",
        "parameters": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "checkout",
        "description": "Place the order (simulate checkout).",
        "parameters": {"type": "object", "properties": {}, "required": []}
    }
]
tool_functions = {
    "get_all_categories": get_all_categories,
    "get_items_by_category": get_items_by_category,
    "get_item_details": get_item_details,
    "search_items": search_items,
    "list_crust_options": list_crust_options,
    "list_topping_options": list_topping_options,
    "add_to_order": add_to_order,
    "remove_from_order": remove_from_order,
    "modify_order_item": modify_order_item,
    "get_order_summary": get_order_summary,
    "checkout": checkout
}
bot = HowdieChatbot(client, system_prompt, functions, tool_functions)
def chat_interface():
    print("=" * 50)
    print("Howdie Chatbot with Memory, Sentiment, and Ordering")
    print("=" * 50)
    print("Type 'quit' to exit, 'help' for commands.\n")
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nHowdie: Goodbye! Have a great day.")
                break
            elif user_input.lower() == 'help':
                print("\nCommands:")
                print("  quit/exit/q - Exit the chatbot")
                print("  help - Show this help message")
                print("  order - Show current order")
                print("  clear - Clear current order")
                continue
            elif user_input.lower() == 'order':
                summary = get_order_summary()
                if summary['item_count'] == 0:
                    print("\nYour order is empty.")
                else:
                    print("\nCurrent Order:")
                    for i, item in enumerate(summary['items']):
                        print(f"  {i+1}. {item['quantity']}x {item['name']} ({item['size']}, {item['crust']}) - ${item['total_price']:.2f}")
                    print(f"  Total: ${summary['total']:.2f}")
                continue
            elif user_input.lower() == 'clear':
                order_manager.clear_order()
                print("\nOrder cleared.")
                continue
            elif not user_input:
                continue
            
            response = bot.chat(user_input)
            print(f"\nHowdie: {response}")
            
        except KeyboardInterrupt:
            print("\n\nHowdie: Goodbye! Have a great day.")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")
if __name__ == "__main__":
    chat_interface()