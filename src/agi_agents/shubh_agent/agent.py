import asyncio
import json
import os
import hashlib
from typing import Dict, Any, List, Tuple
from openai import AsyncOpenAI
from PIL import Image
import io
import base64

from arena import BaseAgent, AgentBrowser, AgentState


SYSTEM_PROMPT = """You are a fast, precise browser automation agent for the REAL benchmark.

You receive:
- Goal: The task to accomplish
- Interactive Elements: List of buttons, inputs, links with REAL selectors you can use
- URL: Current page URL
- Screenshot: Visual state (when provided)
- Previous action result (if any)

You must output ONLY a valid JSON object with this structure:
{
    "thought": "brief reasoning about next action",
    "action": {
        "type": "click" | "fill" | "press" | "wait" | "finished" | "scroll",
        "selector": "USE THE EXACT SELECTOR PROVIDED in the elements list",
        "value": "text to type (for fill action)",
        "key": "key name (for press action)"
    }
}

Action types:
- click: Click an element (provide selector from the elements list)
- fill: Type text into input (provide selector and value)
- press: Press a key like Enter, Escape, Tab (provide key)
- wait: Wait 1 second for page to load
- scroll: Scroll down the page
- finished: Task is complete (provide summary in thought)
  ⚠️  CRITICAL: When using "finished", your "thought" MUST contain the final answer!
  Examples:
  • "There are 437 unread emails in the Inbox." (for counting tasks)
  • "Event 'Team Meeting' updated with location 'Zoom'." (for editing tasks)
  • "Connection request sent to Patricia Miller successfully." (for action tasks)

CRITICAL RULES:
1. **ONLY USE SELECTORS FROM THE ELEMENTS LIST** - Never invent selectors like input[name='...'] or button[aria-label='...']
2. If the elements list shows "Button: 'Edit' → #edit-btn", use "#edit-btn" NOT "button:has-text('Edit')"
3. If you need an element that's not in the list, scroll down to reveal more elements
4. DO NOT GUESS - If the selector you want isn't in the elements list, it doesn't exist yet
5. Be FAST - minimize steps, avoid unnecessary waits
6. After important actions (submit, save, send), wait briefly for confirmation
7. Only call "finished" when you SEE the task is truly complete
8. For dates: try direct input first (YYYY-MM-DD format), then try date pickers if needed

TASK-SPECIFIC STRATEGIES:

**CALENDAR TASKS** (GoCalendar - like Google Calendar):
- Look for event names in the page, click them to edit
- For date changes: try clicking date fields and typing directly (format: MM/DD/YYYY or use date picker)
- For time changes: look for time inputs or dropdowns
- Common buttons: "Edit", "Save", "Update", "Delete"
- Location/description fields are usually text inputs
- Always wait after clicking "Save" to confirm changes

**EMAIL TASKS** (GoMail - like Gmail):
- Compose: Look for "Compose" button, usually top-left
- Recipients: Look for "To:" input field, type email addresses
- Subject: Fill subject line input
- Body: Look for contenteditable div or textarea
- Send: Click "Send" button, wait for confirmation
- Read emails: Click on email subjects in inbox
- Reply: Look for "Reply" button within email view

**SOCIAL NETWORK TASKS** (NetworkIn - like LinkedIn):
- Connections: Look for "Connect" or "Add connection" buttons
- Posts: Look for "Start a post", "Share", or text input areas
- Search: Use search box at top, press Enter after typing
- Accept requests: Look for "Accept" buttons in notifications or connection requests section
- Profiles: Click on names/avatars to view profiles
- Common areas: Home feed, My Network, Notifications

**MEETING/SUITE TASKS** (MarriSuite - like scheduling apps):
- Scheduling: Look for calendar grids, time slots
- Availability: Toggle buttons or checkboxes for time slots
- Attendees: Input fields for email addresses
- Room booking: Dropdowns or selection lists
- Confirmation: Always wait after booking to see success message

COMMON PATTERNS:
1. **Search tasks**: Find search input → fill query → press "Enter" (faster than clicking search button)
2. **Form filling**: Fill all required fields → click submit → wait for confirmation
3. **Navigation**: If element not visible, try scrolling down or clicking navigation menu
4. **Confirmation**: After critical actions, wait 1-2 seconds to verify success
5. **Stuck?**: If selector fails, scroll to find element or look for alternative selector in elements list

Remember: You have REAL selectors now. Use them precisely. Speed + accuracy = success."""


class ShubhAgent(BaseAgent):
    """Fast, reliable agent using GPT-4o for the REAL benchmark."""
    
    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable must be set")
        
        self.client = AsyncOpenAI(api_key=api_key)
        self.max_image_size = 768  # Optimal balance for vision understanding
    
    def _detect_site(self, url: str) -> str:
        """Detect which site we're on for domain-specific policies."""
        if "gocalendar" in url:
            return "gocalendar"
        if "gomail" in url:
            return "gomail"
        if "networkin" in url:
            return "networkin"
        if "marrisuite" in url:
            return "marrisuite"
        return "generic"
    
    def _get_observation(self, state: AgentState) -> Dict[str, Any]:
        """Extract observation from harness state if available."""
        obs = getattr(state, "observation", None)
        if isinstance(obs, dict):
            return obs
        return {}

    def _extract_semantic_elements(self, obs: Dict[str, Any], goal: str) -> List[Dict[str, Any]]:
        """
        Extract semantically relevant elements from observation data.
        Uses axtree_object and dom_object to find task-relevant elements.
        """
        semantic_elements = []

        # Extract goal keywords for filtering
        goal_lower = goal.lower()
        goal_keywords = []

        # Task-specific keywords
        if "create" in goal_lower or "add" in goal_lower or "new" in goal_lower:
            goal_keywords.extend(["create", "add", "new", "compose", "write"])
        if "edit" in goal_lower or "change" in goal_lower or "update" in goal_lower:
            goal_keywords.extend(["edit", "update", "modify", "change", "save"])
        if "delete" in goal_lower or "remove" in goal_lower:
            goal_keywords.extend(["delete", "remove", "trash"])
        if "search" in goal_lower or "find" in goal_lower:
            goal_keywords.extend(["search", "find", "filter"])
        if "email" in goal_lower or "message" in goal_lower:
            goal_keywords.extend(["compose", "send", "reply", "forward", "inbox"])
        if "event" in goal_lower or "meeting" in goal_lower or "calendar" in goal_lower:
            goal_keywords.extend(["event", "calendar", "schedule", "time", "date"])
        if "connect" in goal_lower or "follow" in goal_lower:
            goal_keywords.extend(["connect", "follow", "add", "request"])
        if "unread" in goal_lower or "count" in goal_lower:
            goal_keywords.extend(["inbox", "unread", "count", "number"])

        # Try to extract from axtree_object if available
        axtree = obs.get("axtree_object")
        if axtree:
            try:
                # axtree_object typically has nodes with semantic info
                nodes = []
                if isinstance(axtree, dict):
                    nodes = [axtree]
                elif isinstance(axtree, list):
                    nodes = axtree

                for node in nodes:
                    role = node.get("role", "").lower()
                    name = node.get("name", "").lower()
                    value = node.get("value", "").lower()

                    # Check if node is relevant to task
                    node_text = f"{role} {name} {value}"
                    is_relevant = any(kw in node_text for kw in goal_keywords)

                    # Always include interactive elements
                    interactive_roles = ["button", "textbox", "searchbox", "link", "menuitem"]
                    if role in interactive_roles or is_relevant:
                        elem = {
                            "role": role,
                            "name": name,
                            "value": value,
                            "relevance": "high" if is_relevant else "medium"
                        }
                        semantic_elements.append(elem)
            except Exception as e:
                print(f"  ⚠️  Error extracting from axtree: {str(e)[:100]}")

        # Try to extract from dom_object if available
        dom_obj = obs.get("dom_object")
        if dom_obj and isinstance(dom_obj, dict):
            try:
                # dom_object might have structured DOM info
                # Extract relevant fields if they exist
                for key, value in dom_obj.items():
                    if any(kw in str(key).lower() for kw in goal_keywords):
                        semantic_elements.append({
                            "source": "dom",
                            "key": key,
                            "value": str(value)[:100],
                            "relevance": "high"
                        })
            except Exception as e:
                print(f"  ⚠️  Error extracting from dom_object: {str(e)[:100]}")

        return semantic_elements

    async def _get_dom_fingerprint(self, page) -> str:
        """Generate a fingerprint of current DOM state for loop detection."""
        try:
            # Extract key visible text + interactive element attributes
            fingerprint_data = await page.evaluate("""
                () => {
                    const texts = [];
                    const buttons = Array.from(document.querySelectorAll('button, [role="button"], a'));
                    buttons.slice(0, 20).forEach(b => {
                        const text = b.textContent?.trim() || '';
                        if (text) texts.push(text.substring(0, 30));
                    });
                    const inputs = Array.from(document.querySelectorAll('input, textarea'));
                    inputs.slice(0, 10).forEach(inp => {
                        const val = inp.value || inp.placeholder || '';
                        if (val) texts.push(val.substring(0, 30));
                    });
                    // Add visible modals/dialogs state
                    const modals = document.querySelectorAll('[role="dialog"], .modal, dialog');
                    texts.push(`modals:${modals.length}`);
                    // Add URL path for context
                    texts.push(window.location.pathname);
                    return texts.join('|');
                }
            """)
            # Hash to fixed-length string
            return hashlib.md5(str(fingerprint_data).encode()).hexdigest()[:12]
        except Exception as e:
            # Fallback to URL-only fingerprint
            return hashlib.md5(page.url.encode()).hexdigest()[:12]
    
    def _resize_screenshot(self, screenshot_bytes: bytes) -> str:
        """Resize screenshot and convert to base64 data URL."""
        image = Image.open(io.BytesIO(screenshot_bytes))
        
        # Resize to max dimension while maintaining aspect ratio
        if max(image.size) > self.max_image_size:
            ratio = self.max_image_size / max(image.size)
            new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        # Convert to JPEG
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)  # High quality for better vision
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"
    
    async def _call_llm(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Call GPT-4o and parse JSON response with robust retry/handling."""
        content = ""
        for attempt in range(3):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=256,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
                if content is None:
                    print("  ⚠️  API returned None content")
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                return json.loads(content)

            except json.JSONDecodeError as e:
                print(f"  ⚠️  JSON parse error: {e}. Response: {content[:200] if content else 'None'}")
                if content:
                    try:
                        start = content.find("{")
                        end = content.rfind("}") + 1
                        if start >= 0 and end > start:
                            return json.loads(content[start:end])
                    except Exception:
                        pass
                return {"thought": "Parse error, waiting", "action": {"type": "wait"}}

            except Exception as e:
                err = str(e)
                print(f"  ⚠️  LLM call failed: {err}")
                if "rate_limit" in err.lower() or "429" in err:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                return {"thought": f"API error: {err[:100]}", "action": {"type": "wait"}}

        return {"thought": "API returned empty/incomplete response repeatedly", "action": {"type": "wait"}}
    
    async def _safe_click(self, page, selector: str) -> tuple[bool, str]:
        """Try selector click, fallback to coordinate click."""
        try:
            await page.click(selector, timeout=3000)
            return True, f"Clicked {selector}"
        except Exception as e:
            # Fallback: try to locate element and click coordinates
            try:
                element = await page.query_selector(selector)
                if element:
                    box = await element.bounding_box()
                    if box:
                        x = box['x'] + box['width'] / 2
                        y = box['y'] + box['height'] / 2
                        await page.mouse.click(x, y)
                        await page.wait_for_timeout(300)
                        return True, f"Clicked {selector} at coordinates ({int(x)}, {int(y)})"
            except Exception as fallback_error:
                pass
            
            # If all fails, return original error
            return False, f"Click failed: {str(e)[:100]}"
    
    async def _safe_fill(self, page, selector: str, value: str) -> tuple[bool, str]:
        """Fill input with validation and fallbacks."""
        try:
            await page.fill(selector, value, timeout=3000)
            return True, f"Filled {selector} with '{value}'"
        except Exception as e:
            # Fallback: try click then type
            try:
                element = await page.query_selector(selector)
                if element:
                    await element.click()
                    await page.wait_for_timeout(200)
                    await element.fill(value)
                    return True, f"Filled {selector} with '{value}' (fallback method)"
            except Exception as fallback_error:
                pass
            
            return False, f"Fill failed: {str(e)[:100]}"
    
    async def _execute_action(self, page, action: Dict[str, Any]) -> str:
        """Execute action and return result message."""
        action_type = action.get("type", "").lower()
        
        if action_type == "click":
            selector = action.get("selector", "")
            if not selector:
                return "Error: No selector provided for click"
            success, msg = await self._safe_click(page, selector)
            if success:
                # Longer wait if clicking modal-opening buttons or event names
                modal_keywords = ["create", "compose", "new", "add", "menu", "edit", "open"]
                # Also wait longer for text selectors (likely event names) and gridcell (dates)
                is_likely_modal_trigger = (
                    any(keyword in selector.lower() for keyword in modal_keywords) or
                    selector.startswith("text=") or
                    "gridcell" in selector.lower() or
                    ":has-text(" in selector.lower()
                )
                if is_likely_modal_trigger:
                    await page.wait_for_timeout(3000)  # Extra wait for modal/dialog to render
                    print(f"    ⏱️  Waiting for modal/dialog to render")
                else:
                    await page.wait_for_timeout(800)  # Standard wait
            return msg
        
        elif action_type == "fill":
            selector = action.get("selector", "")
            value = action.get("value", "")
            if not selector or not value:
                return "Error: Missing selector or value for fill"
            success, msg = await self._safe_fill(page, selector, value)
            return msg
        
        elif action_type == "press":
            key = action.get("key", "Enter")
            try:
                await page.keyboard.press(key)
                return f"Pressed {key}"
            except Exception as e:
                return f"Press failed: {e}"
        
        elif action_type == "wait":
            await page.wait_for_timeout(1000)
            return "Waited 1 second"
        
        elif action_type == "scroll":
            try:
                await page.evaluate("window.scrollBy(0, window.innerHeight * 0.8)")
                return "Scrolled down"
            except Exception as e:
                return f"Scroll failed: {e}"
        
        elif action_type == "finished":
            return "Task marked as finished"
        
        else:
            return f"Unknown action type: {action_type}"
    
    async def _get_page_elements(self, page) -> str:
        """Extract actual clickable elements with REAL selectors."""
        elements = []
        
        try:
            # Get buttons with multiple selector strategies
            buttons = await page.query_selector_all("button, [role='button'], a.btn, a[class*='button']")
            for i, btn in enumerate(buttons[:15]):
                try:
                    text = (await btn.inner_text()).strip()[:50]
                    # Get actual attributes
                    attrs = await page.evaluate(
                        "(el) => ({id: el.id, className: el.className, ariaLabel: el.ariaLabel, name: el.name, testId: el.getAttribute('data-testid')})", 
                        btn
                    )
                    
                    # Build actual selector
                    if attrs.get('testId'):
                        selector = f"[data-testid='{attrs['testId']}']"
                    elif attrs.get('id'):
                        selector = f"#{attrs['id']}"
                    elif attrs.get('ariaLabel'):
                        # Escape quotes in aria-label
                        label = attrs['ariaLabel'].replace("'", "\\'")
                        selector = f"button[aria-label='{label}']"
                    elif text:
                        # Use Playwright text selector - escape quotes
                        safe_text = text[:20].replace("'", "\\'")
                        selector = f"button:has-text('{safe_text}')"
                    else:
                        selector = f"button >> nth={i}"
                    
                    elements.append(f"Button: '{text}' → {selector}")
                except Exception as e:
                    continue
            
            # Get inputs and textareas
            inputs = await page.query_selector_all("input, textarea")
            for inp in inputs[:10]:
                try:
                    attrs = await page.evaluate("""(el) => ({
                        type: el.type,
                        name: el.name,
                        placeholder: el.placeholder,
                        id: el.id,
                        ariaLabel: el.ariaLabel,
                        testId: el.getAttribute('data-testid')
                    })""", inp)
                    
                    # Build selector
                    if attrs.get('testId'):
                        selector = f"[data-testid='{attrs['testId']}']"
                    elif attrs.get('id'):
                        selector = f"#{attrs['id']}"
                    elif attrs.get('name'):
                        selector = f"input[name='{attrs['name']}']"
                    elif attrs.get('placeholder'):
                        placeholder = attrs['placeholder'].replace("'", "\\'")
                        selector = f"input[placeholder='{placeholder}']"
                    elif attrs.get('ariaLabel'):
                        label = attrs['ariaLabel'].replace("'", "\\'")
                        selector = f"input[aria-label='{label}']"
                    else:
                        selector = f"input[type='{attrs.get('type', 'text')}']"
                    
                    input_type = attrs.get('type', 'text')
                    placeholder = attrs.get('placeholder', '')
                    elements.append(f"Input[{input_type}]: '{placeholder}' → {selector}")
                except Exception as e:
                    continue
            
            # Get links
            links = await page.query_selector_all("a[href]")
            for i, link in enumerate(links[:10]):
                try:
                    text = (await link.inner_text()).strip()[:40]
                    href = await link.get_attribute("href")
                    attrs = await page.evaluate(
                        "(el) => ({id: el.id, testId: el.getAttribute('data-testid')})", 
                        link
                    )
                    
                    if attrs.get('testId'):
                        selector = f"a[data-testid='{attrs['testId']}']"
                    elif attrs.get('id'):
                        selector = f"a#{attrs['id']}"
                    elif text:
                        safe_text = text[:20].replace("'", "\\'")
                        selector = f"a:has-text('{safe_text}')"
                    else:
                        selector = f"a[href*='{href[:20]}']" if href else f"a >> nth={i}"
                    
                    elements.append(f"Link: '{text}' → {selector}")
                except Exception as e:
                    continue
            
            # Get select dropdowns
            selects = await page.query_selector_all("select")
            for sel in selects[:5]:
                try:
                    attrs = await page.evaluate(
                        "(el) => ({id: el.id, name: el.name, ariaLabel: el.ariaLabel})", 
                        sel
                    )
                    
                    if attrs.get('id'):
                        selector = f"select#{attrs['id']}"
                    elif attrs.get('name'):
                        selector = f"select[name='{attrs['name']}']"
                    else:
                        selector = "select"
                    
                    elements.append(f"Select dropdown → {selector}")
                except Exception as e:
                    continue
            
            return "\n".join(elements[:30]) if elements else "No interactive elements found"
            
        except Exception as e:
            return f"Could not extract page elements: {str(e)[:100]}"
    
    async def _get_page_elements_struct(self, page) -> List[Dict[str, Any]]:
        """Return a structured list of elements for robust validation."""
        out: List[Dict[str, Any]] = []

        try:
            # Buttons
            for btn in (await page.query_selector_all("button, [role='button'], a.btn, a[class*='button']"))[:20]:
                try:
                    text = (await btn.inner_text()).strip()[:50]
                    attrs = await page.evaluate(
                        "(el) => ({id: el.id, className: el.className, ariaLabel: el.ariaLabel, "
                        "name: el.name, testId: el.getAttribute('data-testid')})", btn
                    )
                    if attrs.get("testId"):
                        selector = f"[data-testid='{attrs['testId']}']"
                    elif attrs.get("id"):
                        selector = f"#{attrs['id']}"
                    elif attrs.get("ariaLabel"):
                        label = attrs["ariaLabel"].replace("'", "\\'")
                        selector = f"button[aria-label='{label}']"
                    elif text:
                        selector = f"button:has-text('{text[:20].replace(chr(39), chr(92)+chr(39))}')"
                    else:
                        selector = "button"
                    out.append({"kind": "button", "text": text, "selector": selector})
                except Exception:
                    continue

            # Inputs
            for inp in (await page.query_selector_all("input, textarea"))[:20]:
                try:
                    attrs = await page.evaluate(
                        "(el) => ({type: el.type, name: el.name, placeholder: el.placeholder, "
                        "id: el.id, ariaLabel: el.ariaLabel, testId: el.getAttribute('data-testid')})", inp
                    )
                    if attrs.get("testId"):
                        selector = f"[data-testid='{attrs['testId']}']"
                    elif attrs.get("id"):
                        selector = f"#{attrs['id']}"
                    elif attrs.get("name"):
                        selector = f"input[name='{attrs['name']}']"
                    elif attrs.get("placeholder"):
                        selector = f"input[placeholder='{attrs['placeholder'].replace(chr(39), chr(92)+chr(39))}']"
                    elif attrs.get("ariaLabel"):
                        selector = f"input[aria-label='{attrs['ariaLabel'].replace(chr(39), chr(92)+chr(39))}']"
                    else:
                        selector = f"input[type='{attrs.get('type','text')}']"
                    out.append({"kind": "input", "text": attrs.get("placeholder") or attrs.get("name") or "", "selector": selector})
                except Exception:
                    continue

            # Links
            for link in (await page.query_selector_all("a[href]"))[:15]:
                try:
                    text = (await link.inner_text()).strip()[:40]
                    attrs = await page.evaluate("(el) => ({id: el.id, testId: el.getAttribute('data-testid')})", link)
                    if attrs.get("testId"):
                        selector = f"a[data-testid='{attrs['testId']}']"
                    elif attrs.get("id"):
                        selector = f"a#{attrs['id']}"
                    elif text:
                        selector = f"a:has-text('{text[:20].replace(chr(39), chr(92)+chr(39))}')"
                    else:
                        selector = "a[href]"
                    out.append({"kind": "link", "text": text, "selector": selector})
                except Exception:
                    continue

            # Selects
            for sel in (await page.query_selector_all("select"))[:10]:
                try:
                    attrs = await page.evaluate("(el) => ({id: el.id, name: el.name, ariaLabel: el.ariaLabel})", sel)
                    if attrs.get("id"):
                        selector = f"select#{attrs['id']}"
                    elif attrs.get("name"):
                        selector = f"select[name='{attrs['name']}']"
                    else:
                        selector = "select"
                    out.append({"kind": "select", "text": attrs.get("name") or attrs.get("ariaLabel") or "", "selector": selector})
                except Exception:
                    continue

        except Exception as e:
            print(f"  ⚠️  Error extracting structured elements: {str(e)[:100]}")

        return out

    def _detect_loops(self, state_history: List[Tuple[str, str, str]]) -> Tuple[bool, str]:
        """
        Detect various loop patterns in state history.
        state_history: List of (url, action_sig, dom_fingerprint) tuples
        Returns: (is_loop, loop_type)
        """
        if len(state_history) < 3:
            return False, ""

        # AAA pattern - same state 3+ times in a row
        if len(state_history) >= 3 and state_history[-1] == state_history[-2] == state_history[-3]:
            return True, "AAA"

        # ABAB pattern - alternating between two states
        if len(state_history) >= 4:
            if state_history[-4] == state_history[-2] and state_history[-3] == state_history[-1]:
                if state_history[-4] != state_history[-3]:
                    return True, "ABAB"

        # ABCABC pattern - repeating 3-state cycle
        if len(state_history) >= 6:
            if (state_history[-6] == state_history[-3] and
                state_history[-5] == state_history[-2] and
                state_history[-4] == state_history[-1]):
                return True, "ABCABC"

        # Repeated state within last 5 (but not immediate)
        if len(state_history) >= 5:
            last_state = state_history[-1]
            for i in range(-5, -1):
                if state_history[i] == last_state:
                    return True, "REPEATED_STATE"

        return False, ""

    async def _smart_recovery(self, page, loop_type: str, elements_struct: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Implement smart recovery strategies based on loop type.
        """
        print(f"  🔧 Smart recovery for {loop_type} loop")

        # Strategy 1: Try alternative selectors for common actions
        if loop_type in ["AAA", "REPEATED_STATE"]:
            # Check if we're in a modal/dialog - if so, look for Save/Submit button first
            try:
                modal = await page.query_selector("[role='dialog'], .modal, dialog[open]")
                if modal:
                    # Try to find and click Save/Submit/Update button
                    for sel in ["button:has-text('Save')", "button:has-text('Update')", "button:has-text('Submit')", "button[type='submit']"]:
                        el = await page.query_selector(sel)
                        if el:
                            print(f"    → Clicking Save button to submit form")
                            return {"type": "click", "selector": sel}
            except Exception:
                pass

            # Look for alternative navigation elements
            for elem in elements_struct:
                text = elem.get("text", "").lower()
                if any(keyword in text for keyword in ["back", "close", "cancel", "dismiss"]):
                    print(f"    → Trying to click '{elem['text']}' to break out")
                    return {"type": "click", "selector": elem["selector"]}

            # Last resort: Try pressing Escape to close modals
            print(f"    → Pressing Escape to close potential modal")
            return {"type": "press", "key": "Escape"}

        # Strategy 2: For ABAB, try a third option (scroll)
        if loop_type == "ABAB":
            print(f"    → Scrolling to reveal new elements")
            return {"type": "scroll"}

        # Strategy 3: For ABCABC, try navigating back or refreshing context
        if loop_type == "ABCABC":
            # Try clicking navigation elements or home
            for elem in elements_struct:
                text = elem.get("text", "").lower()
                if any(keyword in text for keyword in ["home", "inbox", "dashboard", "calendar"]):
                    print(f"    → Navigating to '{elem['text']}' to reset context")
                    return {"type": "click", "selector": elem["selector"]}

            print(f"    → Waiting to let UI stabilize")
            return {"type": "wait"}

        # Default: scroll
        return {"type": "scroll"}

    def _parse_goal_calendar(self, goal: str) -> Dict[str, Any]:
        """Parse calendar goal to extract task parameters (create/edit, date/time/recurrence)."""
        import re
        out: Dict[str, Any] = {}
        g = (goal or "")
        g = g.replace("“", "\"").replace("”", "\"").replace("’", "'")
        # Edit/rename
        m = re.search(r'Change the \"(.+?)\" event.*?to \"(.+?)\"', g, re.I)
        if m:
            out["old_title"], out["new_title"] = m.group(1), m.group(2)
        m = re.search(r'update the location to \"(.+?)\"', g, re.I)
        if m:
            out["location"] = m.group(1)
        m = re.search(r'on ([A-Za-z]+ \d{1,2}, \d{4})', g, re.I)
        if m:
            out["date_str"] = m.group(1)
        m = re.search(r'description (?:saying|to) \"(.+?)\"', g, re.I)
        if m:
            out["description"] = m.group(1)
        # Create
        if re.search(r'\bcreate\b', g, re.I):
            out["op"] = "create"
            # Title
            m = re.search(r'(?:create (?:an? )?(?:recurring )?event(?: titled)?|create (?:an? )?recurring)\s*\"(.+?)\"', g, re.I)
            if m:
                out["title"] = m.group(1)
            else:
                m = re.search(r'titled \"(.+?)\"', g, re.I)
                if m:
                    out["title"] = m.group(1)
            # Time range
            m = re.search(r'from\s*([0-9:\sAPMapm]+)\s*(?:-|to|–|—)\s*([0-9:\sAPMapm]+)', g)
            if m:
                out["start_time"], out["end_time"] = m.group(1).strip(), m.group(2).strip()
            else:
                m = re.search(r'\b([0-9]{1,2}(?::[0-9]{2})?\s*[APMapm]{2})\s*(?:-|to|–|—)\s*([0-9]{1,2}(?::[0-9]{2})?\s*[APMapm]{2})', g)
                if m:
                    out["start_time"], out["end_time"] = m.group(1).strip(), m.group(2).strip()
            # Recurrence
            if re.search(r'every weekday', g, re.I):
                out["recurrence"] = "weekday"
            elif re.search(r'\bdaily\b', g, re.I):
                out["recurrence"] = "daily"
            elif re.search(r'\bweekly\b', g, re.I):
                out["recurrence"] = "weekly"
        return out
    
    async def _calendar_policy(self, page, goal: str, elements: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        """Calendar-specific micro-policy for edit/create tasks."""
        info = self._parse_goal_calendar(goal)
        if not info:
            return None

        # Check if modal/dialog is open with multiple strategies
        modal = None
        try:
            # Try multiple selectors for modal detection
            for modal_sel in [
                "[role='dialog']",
                ".modal[style*='display: block']",
                ".MuiDialog-root",
                "dialog[open]",
                "[class*='modal'][class*='open']",
                "[class*='dialog'][class*='open']"
            ]:
                modal = await page.query_selector(modal_sel)
                if modal:
                    # Check if modal is actually visible
                    is_visible = await page.evaluate("(el) => el.offsetParent !== null && window.getComputedStyle(el).display !== 'none'", modal)
                    if is_visible:
                        # Clear the last click flag since modal is now open
                        if hasattr(page, '_last_policy_click'):
                            delattr(page, '_last_policy_click')
                        break
                    modal = None
        except Exception:
            modal = None

        # CREATE FLOW
        if info.get("op") == "create":
            # Open modal if not open yet
            if not modal:
                # Check if we just clicked something (prevent immediate re-click loop)
                last_clicked = getattr(page, '_last_policy_click', None)

                # Click on target date cell if provided
                date_str = info.get("date_str")
                if date_str:
                    try:
                        import datetime
                        day_num = str(datetime.datetime.strptime(date_str, "%B %d, %Y").day)
                        for sel in [f"[role='gridcell']:has-text('{day_num}')", f"text={day_num}", f"button:has-text('{day_num}')"]:
                            # Don't suggest if we just clicked this
                            if last_clicked == sel:
                                continue
                            el = await page.query_selector(sel)
                            if el:
                                page._last_policy_click = sel
                                return {"type": "click", "selector": sel}
                    except Exception:
                        pass
                # Otherwise try top-level create/new buttons
                for sel in ["button:has-text('Create')", "button:has-text('New')", "[role=button]:has-text('Create')"]:
                    try:
                        # Don't suggest if we just clicked this
                        if last_clicked == sel:
                            continue
                        el = await page.query_selector(sel)
                        if el:
                            page._last_policy_click = sel
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue
                # Don't fallback to grid click if we already tried clicking something
                if last_clicked:
                    return None
                # Fallback: click grid to open quick add
                return {"type": "click", "selector": "[role='grid']"}

            # With modal open, fill pieces incrementally
            title = info.get("title")
            if title:
                for sel in ["input[placeholder*='Title' i]", "input[name*=title i]", "#title", "input[aria-label*='Title' i]"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": title}
                    except Exception:
                        continue
            if info.get("start_time") and info.get("end_time"):
                for sel in ["input[placeholder*='Start' i]", "input[name*=start i]", "#start-time", "input[aria-label*='Start' i]"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": info["start_time"]}
                    except Exception:
                        continue
                for sel in ["input[placeholder*='End' i]", "input[name*=end i]", "#end-time", "input[aria-label*='End' i]"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": info["end_time"]}
                    except Exception:
                        continue
            if info.get("recurrence"):
                # Open recurrence UI if available
                for sel in ["button:has-text('Repeat')", "[role=button]:has-text('Repeat')", "button:has-text('Does not repeat')"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue
                # Choose recurrence option
                options_map = {
                    "weekday": ["text=Every weekday", "li:has-text('Every weekday')", "option:has-text('Every weekday')"],
                    "daily": ["text=Daily", "li:has-text('Daily')", "option:has-text('Daily')"],
                    "weekly": ["text=Weekly", "li:has-text('Weekly')", "option:has-text('Weekly')"],
                }
                for sel in options_map.get(info["recurrence"], []):
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue
            if info.get("description"):
                for sel in ["textarea[placeholder*='Description' i]", "textarea[name*=description i]", "#description", "textarea[aria-label*='Description' i]"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": info["description"]}
                    except Exception:
                        continue
            for sel in ["button:has-text('Save')", "button:has-text('Create')", "[role=button]:has-text('Save')"]:
                try:
                    el = await page.query_selector(sel)
                    if el:
                        return {"type": "click", "selector": sel}
                except Exception:
                    continue
            return None

        # EDIT/RENAME FLOW
        if not modal and info.get("old_title"):
            # Check if we just clicked this event (prevent immediate re-click loop)
            last_clicked = getattr(page, '_last_policy_click', None)
            current_selector = f"text={info['old_title']}"

            if last_clicked == current_selector:
                # We just clicked this, let LLM handle waiting for modal
                return None

            # Try to find and click the event
            try:
                el = await page.query_selector(current_selector)
                if el:
                    # Mark that we're clicking this selector
                    page._last_policy_click = current_selector
                    return {"type": "click", "selector": current_selector}
            except Exception:
                pass
            # Event not found, let LLM handle it
            return None

        # Modal is open - now fill the form
        if modal:
            # Check which fields need to be filled and which are already filled
            title_filled = False
            location_filled = False

            if info.get("new_title"):
                for sel in ["input[placeholder*='Title' i]", "input[name*=title i]", "#title", "input[aria-label*='Title' i]", "#event-title-input"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            # Check if already has the target value
                            current_value = await page.evaluate("(el) => el.value", el)
                            if current_value == info["new_title"]:
                                title_filled = True
                            else:
                                return {"type": "fill", "selector": sel, "value": info["new_title"]}
                    except Exception:
                        continue
            else:
                title_filled = True  # Not required

            if info.get("location"):
                for sel in ["input[placeholder*='Location' i]", "input[name*=location i]", "#location", "input[aria-label*='Location' i]", "#event-location-input"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            # Check if already has the target value
                            current_value = await page.evaluate("(el) => el.value", el)
                            if current_value == info["location"]:
                                location_filled = True
                            else:
                                return {"type": "fill", "selector": sel, "value": info["location"]}
                    except Exception:
                        continue
            else:
                location_filled = True  # Not required

            # If all fields are filled, click Save
            if title_filled and location_filled:
                for sel in ["button:has-text('Save')", "button:has-text('Update')", "[role=button]:has-text('Save')", "button[type='submit']"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue

        return None

    async def _networkin_policy(self, page, goal: str, elements: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        """NetworkIn-specific micro-policy for connection/post/search tasks."""
        import re

        goal_lower = goal.lower()

        # CONNECT / ADD CONNECTION tasks
        if "connect" in goal_lower or "add" in goal_lower or "send" in goal_lower and "request" in goal_lower:
            # Extract person's name from goal
            name_match = re.search(r'(?:connect with|add|send request to|connect to)\s+["\']?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)["\']?', goal, re.I)
            target_name = name_match.group(1) if name_match else None

            # Check if we're on a profile page
            if target_name:
                # Look for Connect button
                for sel in ["button:has-text('Connect')", "button:has-text('Add connection')", "[role=button]:has-text('Connect')"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue

                # Not on profile yet, search for the person
                for sel in ["input[placeholder*='Search' i]", "input[name*=search i]", "input[type='search']"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": target_name}
                    except Exception:
                        continue

                # Search filled, now press Enter
                return {"type": "press", "key": "Enter"}

        # POST / SHARE tasks
        if "post" in goal_lower or "share" in goal_lower or "create" in goal_lower:
            # Extract post content
            content_match = re.search(r'["\'](.+?)["\']', goal)
            post_content = content_match.group(1) if content_match else None

            # Look for post input area
            for sel in [
                "textarea[placeholder*='Start a post' i]",
                "textarea[placeholder*='Share' i]",
                "[contenteditable='true']",
                "textarea[name*=post i]"
            ]:
                try:
                    el = await page.query_selector(sel)
                    if el:
                        if post_content:
                            return {"type": "fill", "selector": sel, "value": post_content}
                        else:
                            # Click to open post modal if not filled yet
                            return {"type": "click", "selector": sel}
                except Exception:
                    continue

            # If content is filled, look for Post/Share button
            if post_content:
                for sel in ["button:has-text('Post')", "button:has-text('Share')", "[role=button]:has-text('Post')"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue

        # SEARCH tasks
        if "search" in goal_lower or "find" in goal_lower:
            search_term = None
            term_match = re.search(r'["\'](.+?)["\']', goal)
            if term_match:
                search_term = term_match.group(1)
            else:
                # Try to extract name or term
                term_match = re.search(r'(?:search for|find)\s+([A-Za-z\s]+)', goal_lower)
                if term_match:
                    search_term = term_match.group(1).strip()

            if search_term:
                # Fill search input
                for sel in ["input[placeholder*='Search' i]", "input[name*=search i]", "input[type='search']"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": search_term}
                    except Exception:
                        continue
                # Press Enter after filling
                return {"type": "press", "key": "Enter"}

        # ACCEPT CONNECTION requests
        if "accept" in goal_lower and ("request" in goal_lower or "connection" in goal_lower):
            # Extract person's name from goal if provided
            name_match = re.search(r"(?:accept|from)\s+['\"]?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)['\"]?", goal, re.I)
            target_name = name_match.group(1) if name_match else None

            # Navigate to notifications or connections page if not already there
            if "notification" not in page.url and "connections" not in page.url and "network" not in page.url:
                for sel in [
                    "a:has-text('My Network')",
                    "button:has-text('My Network')",
                    "a:has-text('Notifications')",
                    "button:has-text('Notifications')",
                    "[href*='mynetwork']",
                    "[href*='notifications']",
                    "[href*='network']"
                ]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue

            # If we have a name, look for Accept button near that name
            if target_name:
                # Try to find Accept button near the person's name
                for sel in [f"button:has-text('Accept'):near(text={target_name})", f"button:has-text('Accept')"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue

            # Look for any Accept button
            for sel in ["button:has-text('Accept')", "[role=button]:has-text('Accept')"]:
                try:
                    el = await page.query_selector(sel)
                    if el:
                        return {"type": "click", "selector": sel}
                except Exception:
                    continue

        # VIEW PROFILE tasks
        if "view" in goal_lower and "profile" in goal_lower:
            name_match = re.search(r'profile of ["\']?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)["\']?', goal, re.I)
            target_name = name_match.group(1) if name_match else None

            if target_name:
                # Search for the person first
                for sel in ["input[placeholder*='Search' i]", "input[name*=search i]"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": target_name}
                    except Exception:
                        continue
                # Press Enter
                return {"type": "press", "key": "Enter"}

        return None

    async def _marrisuite_policy(self, page, goal: str, elements: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        """MarriSuite-specific micro-policy for booking/scheduling tasks."""
        import re

        goal_lower = goal.lower()

        # BOOKING / RESERVATION tasks
        if "book" in goal_lower or "reserve" in goal_lower or "schedule" in goal_lower:
            # Extract details from goal
            date_match = re.search(r'(?:on|for)\s+([A-Z][a-z]+\s+\d{1,2}(?:,\s+\d{4})?)', goal, re.I)
            guest_match = re.search(r'(\d+)\s+guests?', goal, re.I)
            room_match = re.search(r'["\'](.+?)["\'].*(?:room|suite)', goal, re.I)

            date_str = date_match.group(1) if date_match else None
            num_guests = guest_match.group(1) if guest_match else None
            room_type = room_match.group(1) if room_match else None

            # Fill date field if present
            if date_str:
                for sel in ["input[placeholder*='Date' i]", "input[name*=date i]", "input[type='date']", "#date"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            # Try direct input first
                            try:
                                from datetime import datetime
                                parsed = datetime.strptime(date_str, "%B %d, %Y")
                                formatted = parsed.strftime("%Y-%m-%d")
                                return {"type": "fill", "selector": sel, "value": formatted}
                            except Exception:
                                return {"type": "click", "selector": sel}
                    except Exception:
                        continue

            # Fill number of guests
            if num_guests:
                for sel in ["input[placeholder*='Guest' i]", "input[name*=guest i]", "select[name*=guest i]"]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "fill", "selector": sel, "value": num_guests}
                    except Exception:
                        continue

            # Select room type
            if room_type:
                for sel in [
                    f"button:has-text('{room_type}')",
                    f"[role=button]:has-text('{room_type}')",
                    f"option:has-text('{room_type}')",
                    "select[name*=room i]"
                ]:
                    try:
                        el = await page.query_selector(sel)
                        if el:
                            return {"type": "click", "selector": sel}
                    except Exception:
                        continue

            # Look for Book/Reserve/Submit buttons
            for sel in ["button:has-text('Book')", "button:has-text('Reserve')", "button:has-text('Submit')", "[role=button]:has-text('Book')"]:
                try:
                    el = await page.query_selector(sel)
                    if el:
                        return {"type": "click", "selector": sel}
                except Exception:
                    continue

        # CHECK AVAILABILITY tasks
        if "check" in goal_lower and "availability" in goal_lower:
            # Look for date picker or availability calendar
            for sel in ["button:has-text('Check availability')", "input[type='date']", "[role=button]:has-text('Check')"]:
                try:
                    el = await page.query_selector(sel)
                    if el:
                        return {"type": "click", "selector": sel}
                except Exception:
                    continue

        return None

    async def step(self, browser: AgentBrowser, state: AgentState) -> AgentState:
        """Execute one agent step."""
        state.step += 1
        
        # Initialize conversation_history if it doesn't exist
        if not hasattr(state, 'conversation_history') or state.conversation_history is None:
            state.conversation_history = []
        
        # Detect site and get observation
        current_url = browser.page.url
        site = self._detect_site(current_url)
        obs = self._get_observation(state)

        # Extract semantic elements from observation for context-aware perception
        semantic_elements = self._extract_semantic_elements(obs, state.goal)

        # Get structured elements for validation
        elements_struct = await self._get_page_elements_struct(browser.page)
        selector_set = {e["selector"] for e in elements_struct}

        # Add semantic context to element prioritization
        if semantic_elements:
            # Boost relevance of elements mentioned in semantic analysis
            semantic_texts = [se.get("name", "").lower() for se in semantic_elements]
            for elem in elements_struct:
                elem_text = elem.get("text", "").lower()
                if any(sem_text in elem_text or elem_text in sem_text for sem_text in semantic_texts if sem_text):
                    elem["relevance"] = "high"
        
        # Try site-specific policy first (all sites now have policies)
        # Track policy failures to fall back to LLM if policy repeatedly fails
        if not hasattr(state, "policy_failures") or state.policy_failures is None:
            state.policy_failures = {}

        policy_action = None
        if site == "gocalendar":
            # Check if calendar policy is disabled due to loops
            calendar_disabled = getattr(state, "calendar_policy_disabled", False)
            if not calendar_disabled:
                policy_action = await self._calendar_policy(browser.page, state.goal, elements_struct)
        elif site == "networkin":
            policy_action = await self._networkin_policy(browser.page, state.goal, elements_struct)
        elif site == "marrisuite":
            policy_action = await self._marrisuite_policy(browser.page, state.goal, elements_struct)
        elif site == "gomail":
            # Attempt fast path for unread count tasks
            goal_lower = (state.goal or "").lower()
            if "unread" in goal_lower and "inbox" in goal_lower:
                try:
                    unread = await browser.page.evaluate("""
                        () => {
                          function findNumberNearInbox(root) {
                            const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
                            while (walker.nextNode()) {
                              const el = walker.currentNode;
                              const txt = (el.textContent || "").trim();
                              if (!txt) continue;
                              // Common patterns: "Inbox (123)", "Inbox 123"
                              const m = txt.match(/Inbox\\s*[(:]?\\s*(\\d{1,5})/i);
                              if (m) return parseInt(m[1], 10);
                            }
                            return null;
                          }
                          return findNumberNearInbox(document.body);
                        }
                    """)
                    if isinstance(unread, (int, float)) and unread >= 0:
                        # Set policy action to finish, let normal flow handle it
                        state._policy_thought = f"There are {int(unread)} unread emails in the Inbox."
                        policy_action = {"type": "finished"}
                        print("  🤖 Policy Action (gomail unread): finish with DOM-derived answer")
                        # Don't return early, let the normal flow below handle finishing
                except Exception:
                    pass  # fall back to LLM below
            # Expanded GoMail policies: compose, reply, search
            try:
                import re as _re

                # COMPOSE EMAIL tasks
                if "compose" in goal_lower or "send" in goal_lower and "email" in goal_lower:
                    # Extract recipient, subject, body from goal
                    to_match = _re.search(r'to ["\']?([^"\']+@[^"\']+\.[^"\']+)["\']?', state.goal, _re.I)
                    subject_match = _re.search(r'subject ["\'](.+?)["\']', state.goal, _re.I)
                    body_match = _re.search(r'(?:body|message|content) ["\'](.+?)["\']', state.goal, _re.I)

                    to_addr = to_match.group(1) if to_match else None
                    subject = subject_match.group(1) if subject_match else None
                    body = body_match.group(1) if body_match else None

                    # Check if compose window is open
                    compose_open = await browser.page.query_selector("[role='dialog'], .compose-window, [aria-label*='Compose' i]")

                    if not compose_open:
                        # Click Compose button
                        for sel in ["button:has-text('Compose')", "[role=button]:has-text('Compose')", "a:has-text('Compose')"]:
                            el = await browser.page.query_selector(sel)
                            if el:
                                policy_action = {"type": "click", "selector": sel}
                                break
                    else:
                        # Fill fields incrementally
                        if to_addr:
                            for sel in ["input[placeholder*='To' i]", "input[name*=to i]", "#to", "input[aria-label*='To' i]"]:
                                el = await browser.page.query_selector(sel)
                                if el:
                                    policy_action = {"type": "fill", "selector": sel, "value": to_addr}
                                    break
                        elif subject:
                            for sel in ["input[placeholder*='Subject' i]", "input[name*=subject i]", "#subject"]:
                                el = await browser.page.query_selector(sel)
                                if el:
                                    policy_action = {"type": "fill", "selector": sel, "value": subject}
                                    break
                        elif body:
                            for sel in ["[contenteditable='true']", "textarea[aria-label*='Body' i]", "div[role='textbox']"]:
                                el = await browser.page.query_selector(sel)
                                if el:
                                    policy_action = {"type": "fill", "selector": sel, "value": body}
                                    break
                        else:
                            # All fields filled, send
                            for sel in ["button:has-text('Send')", "[role=button]:has-text('Send')"]:
                                el = await browser.page.query_selector(sel)
                                if el:
                                    policy_action = {"type": "click", "selector": sel}
                                    break

                # REPLY TO EMAIL tasks
                elif "reply" in goal_lower:
                    # Find reply button or text area
                    reply_btn = await browser.page.query_selector("button:has-text('Reply')")
                    if reply_btn:
                        policy_action = {"type": "click", "selector": "button:has-text('Reply')"}
                    else:
                        # Extract reply content
                        reply_match = _re.search(r'(?:reply|saying) ["\'](.+?)["\']', state.goal, _re.I)
                        reply_content = reply_match.group(1) if reply_match else None
                        if reply_content:
                            # Fill reply textbox
                            for sel in ["[contenteditable='true']", "textarea[aria-label*='Reply' i]", "div[role='textbox']"]:
                                el = await browser.page.query_selector(sel)
                                if el:
                                    policy_action = {"type": "fill", "selector": sel, "value": reply_content}
                                    break
                            # Send reply
                            if not policy_action:
                                for sel in ["button:has-text('Send')", "[role=button]:has-text('Send')"]:
                                    el = await browser.page.query_selector(sel)
                                    if el:
                                        policy_action = {"type": "click", "selector": sel}
                                        break

                # SEARCH tasks with verification
                elif "search" in goal_lower:
                    term = None
                    m = _re.search(r'["](.+?)["]', state.goal or "")
                    if m:
                        term = m.group(1)
                    else:
                        m = _re.search(r'search\\s+([A-Za-z0-9\\s]+)', goal_lower)
                        if m:
                            term = m.group(1).strip()
                    if term:
                        # Check if search already executed (results visible)
                        results_visible = await browser.page.query_selector("text=Search results")
                        if not results_visible:
                            # Prefer search input fields
                            for sel in ["input[placeholder*='Search' i]", "input[name*=search i]", "input[type='search']"]:
                                el = await browser.page.query_selector(sel)
                                if el:
                                    policy_action = {"type": "fill", "selector": sel, "value": term}
                                    break
                            if not policy_action:
                                # Try pressing Enter in case term already present
                                policy_action = {"type": "press", "key": "Enter"}
                        else:
                            # Results visible, can finish
                            policy_action = {"type": "finished"}

            except Exception:
                pass
        
        # Track if thought was set by policy
        policy_thought = None

        # If policy provides action, use it; otherwise call LLM
        if policy_action:
            action = policy_action
            # Check if thought was already set by policy (stored temporarily)
            if hasattr(state, '_policy_thought') and state._policy_thought:
                thought = state._policy_thought
                delattr(state, '_policy_thought')  # Clean up
            else:
                thought = f"Policy: {policy_action.get('type')} action"
            print(f"  🤖 Policy Action: {action}")
        else:
            # Optimized screenshot policy: only when DOM changes significantly
            screenshot_url = None
            current_dom_fp = await self._get_dom_fingerprint(browser.page)

            # Track last DOM fingerprint for screenshot decision
            if not hasattr(state, "last_screenshot_dom") or state.last_screenshot_dom is None:
                state.last_screenshot_dom = ""

            # Take screenshot if:
            # 1. First step, or
            # 2. DOM changed significantly (fingerprint changed), or
            # 3. Every 4 steps as fallback
            should_screenshot = (
                state.step == 1 or
                current_dom_fp != state.last_screenshot_dom or
                state.step % 4 == 0
            )

            if should_screenshot:
                screenshot_bytes = await browser.page.screenshot(type="jpeg", quality=85)
                screenshot_url = self._resize_screenshot(screenshot_bytes)
                state.last_screenshot_dom = current_dom_fp

            # Optimized element extraction: cache when DOM is stable
            if not hasattr(state, "cached_elements") or state.cached_elements is None:
                state.cached_elements = {}
                state.cached_elements_dom = ""

            # Use cached elements if DOM hasn't changed
            if state.cached_elements_dom == current_dom_fp and state.cached_elements:
                page_elements = state.cached_elements.get("text", "")
            else:
                # Get fresh page elements
                page_elements = await self._get_page_elements(browser.page)
                state.cached_elements = {"text": page_elements}
                state.cached_elements_dom = current_dom_fp
            
            # Build messages for LLM
            # First message: include goal and screenshot
            if not state.conversation_history:
                content_parts = [
                    {"type": "text", "text": f"Goal: {state.goal}\n\nCurrent URL: {current_url}\n\nInteractive elements:\n{page_elements}\n\nProvide your next action in JSON format."}
                ]
                if screenshot_url:
                    content_parts.append({"type": "image_url", "image_url": {"url": screenshot_url}})
                user_message = {
                    "role": "user",
                    "content": content_parts
                }
            else:
                # Subsequent messages: ALWAYS include goal to prevent forgetting task
                last_result = state.conversation_history[-1] if state.conversation_history else "Starting task"
                content_parts = [
                    {"type": "text", "text": (
                        f"Goal: {state.goal}\n"
                        f"Current URL: {current_url}\n"
                        f"Last result: {last_result}\n\n"
                        f"Interactive elements (use exact selectors):\n{page_elements}\n\n"
                        "Provide your next action in JSON format."
                    )}
                ]
                if screenshot_url:
                    content_parts.append({"type": "image_url", "image_url": {"url": screenshot_url}})
                user_message = {
                    "role": "user",
                    "content": content_parts
                }
            
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                user_message
            ]
            
            # Get LLM response
            response = await self._call_llm(messages)
            
            thought = response.get("thought", "No thought provided")
            action = response.get("action", {"type": "wait"})
            
            # Validate selector against structured elements
            if action.get("type") in ["click", "fill"]:
                sel = action.get("selector", "")
                # Allow Playwright text= only if visible in struct text content
                if sel.startswith("text="):
                    visible_text = sel.split("=", 1)[1].strip()
                    if not any(visible_text in (e["text"] or "") for e in elements_struct):
                        print(f"  ⚠️  INVALID text= selector not seen in elements")
                        action = {"type": "scroll"}
                elif sel and sel not in selector_set:
                    # Final fallback: check if it's actually in DOM now
                    try:
                        handle = await browser.page.query_selector(sel)
                        if not handle:
                            print(f"  ⚠️  INVALID selector (not in elements/DOM): {sel}")
                            action = {"type": "scroll"}
                    except Exception:
                        print(f"  ⚠️  INVALID selector (query failed): {sel}")
                        action = {"type": "scroll"}
        
        # Enhanced loop detection with DOM fingerprinting
        if not hasattr(state, "state_history") or state.state_history is None:
            state.state_history = []

        # Get DOM fingerprint for current state
        dom_fp = await self._get_dom_fingerprint(browser.page)

        # Create state signature: (url, action_type+selector, dom_fingerprint)
        action_sig = f"{action.get('type')}:{action.get('selector', '')}"
        state_sig = (browser.page.url, action_sig, dom_fp)

        # Check for loops before executing action
        is_loop, loop_type = self._detect_loops(state.state_history)
        if is_loop and action.get("type") != "finished":
            print(f"  ⚠️  Detected {loop_type} loop")

            # Track consecutive recovery attempts to prevent recovery loops
            if not hasattr(state, "recovery_count"):
                state.recovery_count = 0

            # Only apply smart recovery if we haven't done it too many times in a row
            if state.recovery_count < 2:
                # Disable calendar policy if in a loop on calendar site
                if site == "gocalendar":
                    if not hasattr(state, "calendar_policy_disabled"):
                        state.calendar_policy_disabled = False
                    if not state.calendar_policy_disabled:
                        state.calendar_policy_disabled = True
                        print(f"  🚫 Disabling calendar policy, letting LLM take over")

                # Use smart recovery strategy
                recovery_action = await self._smart_recovery(browser.page, loop_type, elements_struct)
                action = recovery_action
                state.recovery_count += 1
                # Update action signature for state history
                action_sig = f"{action.get('type')}:{action.get('selector', '')}"
                state_sig = (browser.page.url, action_sig, dom_fp)
            else:
                # Too many recovery attempts, let LLM handle it
                print(f"  🚫 Too many recovery attempts, letting LLM continue")
                state.recovery_count = 0  # Reset counter
        else:
            # Not a loop, reset recovery counter
            if hasattr(state, "recovery_count"):
                state.recovery_count = 0

        # Append to state history (keep last 10 for pattern detection)
        state.state_history.append(state_sig)
        if len(state.state_history) > 10:
            state.state_history = state.state_history[-10:]
        
        print(f"  💭 Thought: {thought}")
        print(f"  🎬 Action: {action}")
        
        # Execute action
        action_result = await self._execute_action(browser.page, action)
        print(f"  ✅ Result: {action_result}")
        
        # Store in conversation history (keep last 3 turns to save tokens)
        state.conversation_history.append(action_result)
        if len(state.conversation_history) > 3:
            state.conversation_history = state.conversation_history[-3:]
        
        # Check if finished - validate with comprehensive domain-specific predicates
        if action.get("type") == "finished":
            # Set agent_response - prefer action['thought'] if provided, otherwise use thought
            state.agent_response = action.get("thought", thought)
            ok = True
            goal_lower = (state.goal or "").lower()

            if site == "gocalendar":
                info = self._parse_goal_calendar(state.goal)
                # Validate event rename/edit
                if info.get("new_title"):
                    try:
                        el = await browser.page.query_selector(f"text={info['new_title']}")
                        ok = bool(el)
                        if ok:
                            thought = f"Event renamed to '{info['new_title']}' successfully."
                    except Exception:
                        ok = False
                # Validate event creation
                elif info.get("op") == "create" and info.get("title"):
                    try:
                        el = await browser.page.query_selector(f"text={info['title']}")
                        ok = bool(el)
                        if ok:
                            thought = f"Event '{info['title']}' created successfully."
                    except Exception:
                        ok = False
                # Validate location/description updates
                elif info.get("location"):
                    try:
                        el = await browser.page.query_selector(f"text={info['location']}")
                        ok = bool(el)
                        if ok:
                            thought = f"Event location updated to '{info['location']}'."
                    except Exception:
                        ok = False

            elif site == "gomail":
                import re as _re
                # Validate unread count task
                if "unread" in goal_lower and "inbox" in goal_lower:
                    try:
                        unread = await browser.page.evaluate("""
                            () => {
                              function findNumberNearInbox(root) {
                                const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
                                while (walker.nextNode()) {
                                  const el = walker.currentNode;
                                  const txt = (el.textContent || "").trim();
                                  if (!txt) continue;
                                  const m = txt.match(/Inbox\\s*[(:]?\\s*(\\d{1,5})/i);
                                  if (m) return parseInt(m[1], 10);
                                }
                                return null;
                              }
                              return findNumberNearInbox(document.body);
                            }
                        """)
                        if isinstance(unread, (int, float)) and unread >= 0:
                            thought = f"There are {int(unread)} unread emails in the Inbox."
                        else:
                            ok = False
                    except Exception:
                        ok = False
                # Validate compose/send task
                elif "compose" in goal_lower or "send" in goal_lower:
                    # Look for success confirmation
                    try:
                        sent_confirm = await browser.page.query_selector("text=Message sent")
                        if not sent_confirm:
                            sent_confirm = await browser.page.query_selector("text=Sent")
                        ok = bool(sent_confirm)
                        if ok:
                            thought = "Email sent successfully."
                    except Exception:
                        ok = False
                # Validate reply task
                elif "reply" in goal_lower:
                    try:
                        reply_confirm = await browser.page.query_selector("text=Reply sent")
                        if not reply_confirm:
                            reply_confirm = await browser.page.query_selector("text=Sent")
                        ok = bool(reply_confirm)
                        if ok:
                            thought = "Reply sent successfully."
                    except Exception:
                        ok = False
                # Validate search task
                elif "search" in goal_lower:
                    # Check if results are displayed
                    try:
                        results = await browser.page.query_selector("text=results")
                        if not results:
                            # Check if any email is visible after search
                            results = await browser.page.query_selector("[role='row'], .email-item")
                        ok = bool(results)
                        if ok:
                            thought = "Search completed and results displayed."
                    except Exception:
                        ok = False

            elif site == "networkin":
                import re as _re
                # Validate connection request
                if "connect" in goal_lower or "add" in goal_lower:
                    try:
                        # Look for confirmation or "Pending" state
                        pending = await browser.page.query_selector("text=Pending")
                        if not pending:
                            pending = await browser.page.query_selector("text=Request sent")
                        ok = bool(pending)
                        if ok:
                            name_match = _re.search(r'(?:connect with|add)\s+["\']?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', state.goal, _re.I)
                            name = name_match.group(1) if name_match else "user"
                            thought = f"Connection request sent to {name} successfully."
                    except Exception:
                        ok = False
                # Validate post creation
                elif "post" in goal_lower or "share" in goal_lower:
                    try:
                        # Look for post in feed
                        content_match = _re.search(r'["\'](.+?)["\']', state.goal)
                        content = content_match.group(1) if content_match else None
                        if content:
                            post_elem = await browser.page.query_selector(f"text={content[:30]}")
                            ok = bool(post_elem)
                            if ok:
                                thought = f"Post created successfully."
                        else:
                            # Generic validation
                            ok = True
                            thought = "Post created successfully."
                    except Exception:
                        ok = False
                # Validate search task
                elif "search" in goal_lower or "find" in goal_lower:
                    try:
                        # Check if results are visible
                        results = await browser.page.query_selector("[role='article'], .search-result, .profile-card")
                        ok = bool(results)
                        if ok:
                            thought = "Search completed and results displayed."
                    except Exception:
                        ok = False

            elif site == "marrisuite":
                import re as _re
                # Validate booking/reservation
                if "book" in goal_lower or "reserve" in goal_lower:
                    try:
                        # Look for confirmation message
                        confirm = await browser.page.query_selector("text=Confirmation")
                        if not confirm:
                            confirm = await browser.page.query_selector("text=Reserved")
                        if not confirm:
                            confirm = await browser.page.query_selector("text=Booked")
                        ok = bool(confirm)
                        if ok:
                            thought = "Reservation completed successfully."
                    except Exception:
                        ok = False
                # Validate availability check
                elif "check" in goal_lower and "availability" in goal_lower:
                    try:
                        # Check if calendar or availability grid is visible
                        avail = await browser.page.query_selector("[role='grid'], .availability-calendar, .date-picker")
                        ok = bool(avail)
                        if ok:
                            thought = "Availability displayed."
                    except Exception:
                        ok = False

            if ok:
                state.finished = True
                # CRITICAL: Ensure agent_response is set before returning
                if not hasattr(state, 'agent_response') or not state.agent_response:
                    state.agent_response = thought
                print(f"  🏁 Task finished with answer: {thought[:150]}")
                print(f"  📝 Agent response set to: {state.agent_response[:150] if state.agent_response else 'EMPTY'}")
            else:
                print("  ⚠️  Finished rejected: predicate not satisfied")
                action = {"type": "scroll"}

        return state

