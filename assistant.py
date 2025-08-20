
import streamlit as st
import pandas as pd
import os
from io import BytesIO, StringIO
from autogen import AssistantAgent, UserProxyAgent, config_list_from_json
from langchain_openai import AzureChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import json

# Load environment variables (for OpenAI API keys)
from dotenv import load_dotenv
load_dotenv()

# --- Configuration for Autogen/OpenAI ---
# Ensure your AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT_NAME are set in your .env file
try:
    config_list = [
        {
            "model": os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o"),
            "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
            "base_url": os.getenv("AZURE_OPENAI_ENDPOINT"),
            "api_type": "azure",
            "api_version": "2024-02-01", # Ensure this matches your deployment's API version
        }
    ]
except Exception as e:
    st.error(f"Error loading OpenAI configuration. Please ensure .env variables are set. Details: {e}")
    config_list = [] # Fallback to empty list to prevent further errors

# --- Streamlit Application UI ---
st.set_page_config(layout="wide", page_title="Data Mapping Q&A")

st.title("📊 Data Mapping Assistant")
st.write("Upload your Excel mapping file and get insights into your source-to-target data transformations using structured inputs or natural language questions.")

st.markdown("---")

# --- Session State Initialization ---
if 'df_mappings' not in st.session_state:
    st.session_state.df_mappings = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'selected_source_table' not in st.session_state:
    st.session_state.selected_source_table = "Select a Source Table"
if 'selected_source_column' not in st.session_state:
    st.session_state.selected_source_column = "Select a Source Column"
if 'selected_target_table' not in st.session_state:
    st.session_state.selected_target_table = "Select a Target Table"
if 'selected_target_column' not in st.session_state:
    st.session_state.selected_target_column = "Select a Target Column"
if 'instruction_text' not in st.session_state:
    st.session_state.instruction_text = ""


# --- 1. File Upload Section ---
st.header("1. Upload Your Mapping Excel File")
uploaded_file = st.file_uploader(
    "Choose an Excel file (.xlsx)",
    type=["xlsx"],
    help="The Excel file should contain columns like 'Source Table', 'Source Column', 'Target Table', 'Target Column', and optionally 'Mapping Logic'."
)

if uploaded_file is not None:
    try:
        df_temp = pd.read_excel(uploaded_file)
        
        # Validate essential columns
        required_cols = ['Source Table', 'Source Column', 'Target Table', 'Target Column']
        missing_cols = [col for col in required_cols if col not in df_temp.columns]
        
        if missing_cols:
            st.error(f"Error: The uploaded Excel file is missing the following required columns: {', '.join(missing_cols)}. Please ensure these columns exist and try again.")
            st.session_state.df_mappings = None
        else:
            st.session_state.df_mappings = df_temp
            st.success("Excel file loaded successfully! Here's a preview:")
            st.dataframe(st.session_state.df_mappings.head())
            
            if 'Mapping Logic' not in st.session_state.df_mappings.columns:
                st.info("Tip: Consider adding a 'Mapping Logic' column to your Excel for more detailed responses.")
            
            # Reset dropdowns when a new file is uploaded
            st.session_state.selected_source_table = "Select a Source Table"
            st.session_state.selected_source_column = "Select a Source Column"
            st.session_state.selected_target_table = "Select a Target Table"
            st.session_state.selected_target_column = "Select a Target Column"
            st.session_state.instruction_text = ""
            st.session_state.chat_history = [] # Clear chat history on new file upload

    except Exception as e:
        st.error(f"Error reading Excel file: {e}. Please ensure it's a valid .xlsx file and not corrupted.")
        st.session_state.df_mappings = None

st.markdown("---")

# --- 2. Structured Input Section ---
st.header("2. Specify Mapping Details (Optional)")

if st.session_state.df_mappings is not None and not st.session_state.df_mappings.empty:
    col1, col2 = st.columns(2)

    # Get unique source tables for dropdown
    source_tables = ["Select a Source Table"] + sorted(st.session_state.df_mappings['Source Table'].astype(str).unique().tolist())
    with col1:
        selected_source_table = st.selectbox(
            "Source Table:",
            source_tables,
            index=source_tables.index(st.session_state.selected_source_table),
            key="source_table_select"
        )
        st.session_state.selected_source_table = selected_source_table

    # Get unique source columns based on selected source table
    source_columns = ["Select a Source Column"]
    if selected_source_table != "Select a Source Table":
        source_columns.extend(
            sorted(
                st.session_state.df_mappings[
                    st.session_state.df_mappings['Source Table'].astype(str) == selected_source_table
                ]['Source Column'].astype(str).unique().tolist()
            )
        )
    with col1:
        selected_source_column = st.selectbox(
            "Source Column:",
            source_columns,
            index=source_columns.index(st.session_state.selected_source_column) if st.session_state.selected_source_column in source_columns else 0,
            key="source_column_select"
        )
        st.session_state.selected_source_column = selected_source_column
        

    # Get unique target tables for dropdown
    target_tables = ["Select a Target Table"] + sorted(st.session_state.df_mappings['Target Table'].astype(str).unique().tolist())
    with col2:
        selected_target_table = st.selectbox(
            "Target Table:",
            target_tables,
            index=target_tables.index(st.session_state.selected_target_table),
            key="target_table_select"
        )
        st.session_state.selected_target_table = selected_target_table

    # Get unique target columns based on selected target table
    target_columns = ["Select a Target Column"]
    if selected_target_table != "Select a Target Table":
        target_columns.extend(
            sorted(
                st.session_state.df_mappings[
                    st.session_state.df_mappings['Target Table'].astype(str) == selected_target_table
                ]['Target Column'].astype(str).unique().tolist()
            )
        )
    with col2:
        selected_target_column = st.selectbox(
            "Target Column:",
            target_columns,
            index=target_columns.index(st.session_state.selected_target_column) if st.session_state.selected_target_column in target_columns else 0,
            key="target_column_select"
        )
        st.session_state.selected_target_column = selected_target_column

    instruction_text = st.text_area(
        "Additional Instructions/Context:",
        value=st.session_state.instruction_text,
        placeholder="e.g., Explain the logic in detail, or only show direct mappings. Generate a SQL query.",
        key="instruction_text_area"
    )
    st.session_state.instruction_text = instruction_text
    
    st.markdown("---")
    st.header("3. Ask Your Question")
    user_question = st.text_area(
        "Alternatively, enter a natural language question (or combine with selections above):",
        placeholder="e.g., What does 'CustomerID' in the source map to in the target? Or, show me all mappings for the 'Orders' table. Provide the SQL query for this.",
        key="user_question_text"
    )

    if st.button("Get Mapping Info", key="get_mapping_btn_final"):
        # Construct the full query for Autogen
        full_query_parts = []
        if selected_source_table != "Select a Source Table":
            full_query_parts.append(f"Source Table: '{selected_source_table}'")
            if selected_source_column != "Select a Source Column":
                full_query_parts.append(f"Source Column: '{selected_source_column}'")
        
        if selected_target_table != "Select a Target Table":
            full_query_parts.append(f"Target Table: '{selected_target_table}'")
            if selected_target_column != "Select a Target Column":
                full_query_parts.append(f"Target Column: '{selected_target_column}'")

        if user_question.strip():
            full_query_parts.append(f"Natural Language Question: '{user_question.strip()}'")

        if instruction_text.strip():
            full_query_parts.append(f"Instructions: '{instruction_text.strip()}'")

        final_query = "\n".join(full_query_parts) if full_query_parts else ""

        if not final_query.strip():
            st.warning("Please provide input using the dropdowns, text area, or natural language question.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": final_query})
            st.session_state.chat_history.append({"role": "assistant", "content": "Processing your request..."})
            st.rerun()
else:
    st.info("Please upload an Excel mapping file to enable the structured input and Q&A sections.")

st.markdown("---")

# --- 4. Display Chat History & Autogen Logic ---
st.header("4. Conversation & Results")

# Display chat history first
for message in st.session_state.chat_history:
    if message["role"] == "user":
        st.chat_message("user").write(message["content"])
    else:
        st.chat_message("assistant").write(message["content"])

# Only process the last question if it's new and awaiting a response
if st.session_state.df_mappings is not None and st.session_state.chat_history and st.session_state.chat_history[-1]["content"] == "Processing your request...":
    last_user_input_message = st.session_state.chat_history[-2]["content"] # Get the actual user input

    if not config_list:
        st.session_state.chat_history[-1]["content"] = "AI assistant is not configured. Please check your environment variables."
        st.rerun()

    else:
        with st.spinner("AI Assistant is thinking..."):
            # --- Define the mapping lookup tool ---
            def get_mapping_details(
                source_table: str = None, 
                source_column: str = None, 
                target_table: str = None, 
                target_column: str = None, 
                query_term: str = None, 
                query_type: str = None,
                generate_sql: bool = False
            ):
                """
                Retrieves mapping details from the loaded DataFrame based on provided parameters.
                Parameters can be:
                - source_table: Name of the source table.
                - source_column: Name of the source column.
                - target_table: Name of the target table.
                - target_column: Name of the target column.
                - query_term: A general term to search across all relevant fields (tables/columns).
                - query_type: 'column', 'source_table', or 'target_table' for general queries.
                - generate_sql: If True, generate a SQL SELECT statement based on the mappings found.
                
                This function is flexible and can handle combinations of inputs.
                Prioritizes specific table/column inputs over general query_term/query_type.
                Returns a dictionary with 'mappings' (list of strings) and 'sql_query' (string).
                """
                df = st.session_state.df_mappings.copy()
                results = []
                sql_columns = []
                sql_from_clause_tables = set()
                
                # Start with the full DataFrame and filter down
                filtered_df = df.copy()

                # Apply filters based on specific inputs first
                if source_table and source_table != "Select a Source Table":
                    filtered_df = filtered_df[filtered_df['Source Table'].astype(str).str.lower() == source_table.lower()]
                if source_column and source_column != "Select a Source Column":
                    filtered_df = filtered_df[filtered_df['Source Column'].astype(str).str.lower() == source_column.lower()]
                if target_table and target_table != "Select a Target Table":
                    filtered_df = filtered_df[filtered_df['Target Table'].astype(str).str.lower() == target_table.lower()]
                if target_column and target_column != "Select a Target Column":
                    filtered_df = filtered_df[filtered_df['Target Column'].astype(str).str.lower() == target_column.lower()]

                # If no specific inputs were provided but a general query_term/query_type is present
                if filtered_df.empty and query_term:
                    query_term_lower = query_term.lower()
                    if query_type == "column":
                        col_matches = df[
                            df['Source Column'].astype(str).str.lower().str.contains(query_term_lower, na=False) |
                            df['Target Column'].astype(str).str.lower().str.contains(query_term_lower, na=False)
                        ]
                        filtered_df = pd.concat([filtered_df, col_matches]).drop_duplicates().reset_index(drop=True)
                    elif query_type == "source_table":
                        filtered_df = df[df['Source Table'].astype(str).str.lower().str.contains(query_term_lower, na=False)]
                    elif query_type == "target_table":
                        filtered_df = df[df['Target Table'].astype(str).str.lower().str.contains(query_term_lower, na=False)]
                    elif not query_type: # General search across all relevant fields if type is not specified
                         all_matches = df[
                            df['Source Table'].astype(str).str.lower().str.contains(query_term_lower, na=False) |
                            df['Source Column'].astype(str).str.lower().str.contains(query_term_lower, na=False) |
                            df['Target Table'].astype(str).str.lower().str.contains(query_term_lower, na=False) |
                            df['Target Column'].astype(str).str.lower().str.contains(query_term_lower, na=False)
                        ]
                         filtered_df = pd.concat([filtered_df, all_matches]).drop_duplicates().reset_index(drop=True)


                if not filtered_df.empty:
                    for idx, row in filtered_df.iterrows():
                        source_tbl = row.get('Source Table', 'N/A')
                        source_col = row.get('Source Column', 'N/A')
                        target_tbl = row.get('Target Table', 'N/A')
                        target_col = row.get('Target Column', 'N/A')
                        mapping_logic = row.get('Mapping Logic', 'No specific logic provided.').replace('\n', ' ')
                        
                        results.append(f"Source: {source_tbl}.{source_col} -> Target: {target_tbl}.{target_col}. Logic: {mapping_logic}")
                        
                        # For SQL generation
                        if source_tbl != 'N/A' and source_col != 'N/A' and target_tbl != 'N/A' and target_col != 'N/A':
                            sql_columns.append(f"{source_tbl}.{source_col} AS {target_tbl}.{target_col}")
                            sql_from_clause_tables.add(source_tbl)
                            sql_from_clause_tables.add(target_tbl)
                
                sql_query = ""
                if generate_sql and sql_columns:
                    select_clause = "SELECT\n    " + ",\n    ".join(sql_columns)
                    from_clause = "FROM " + ", ".join(sorted(list(sql_from_clause_tables)))
                    
                    # Very basic JOINing suggestion - assumes columns with same name are join keys
                    # This is a placeholder; real SQL generation would need more context/logic
                    join_conditions = []
                    if len(sql_from_clause_tables) > 1:
                        # Attempt to find common columns for a JOIN, very simplistic
                        common_cols = []
                        for s_col in filtered_df['Source Column'].astype(str).unique():
                            if s_col in filtered_df['Target Column'].astype(str).unique():
                                common_cols.append(s_col)
                        
                        if common_cols:
                            # Simplistic join: just list common columns for ON clause
                            join_conditions.append(f"ON {list(sql_from_clause_tables)[0]}.{common_cols[0]} = {list(sql_from_clause_tables)[1]}.{common_cols[0]}")
                        
                    sql_query = f"{select_clause}\n{from_clause}"
                    if join_conditions:
                        sql_query += f"\n{' '.join(join_conditions)}"
                    sql_query += ";"


                if results:
                    return {"mappings": results, "sql_query": sql_query}
                else:
                    return {"mappings": [f"No mapping found for the specified criteria. Please try a different combination or broader terms."], "sql_query": ""}


            # --- Autogen Agent Setup ---
            # Create a UserProxyAgent instance to represent the user and execute tools
            user_proxy = UserProxyAgent(
                name="user_proxy",
                is_termination_msg=lambda x: x.get("content", "") and x.get("content", "").rstrip().endswith("TERMINATE"),
                human_input_mode="NEVER", # In Streamlit, human input is through the UI
                max_consecutive_auto_reply=10,
                code_execution_config={"last_n_messages": 1, "work_dir": "coding", "use_docker": False}, # Set use_docker to True if docker is installed
                llm_config=False, # User proxy doesn't need an LLM
                system_message="A human admin for the mapping assistant."
            )

            # Register the get_mapping_details function as a tool for the user_proxy
            # This allows the AssistantAgent to ask the user_proxy to execute this function
            user_proxy.register_function(
                function_map={
                    "get_mapping_details": get_mapping_details
                }
            )

            # Create an AssistantAgent instance to act as the AI assistant
            assistant = AssistantAgent(
                name="mapping_assistant",
                system_message="""You are a helpful data mapping assistant.
                Your goal is to answer questions about data mappings using the `get_mapping_details` tool.
                The user will provide information via structured inputs (source_table, source_column, target_table, target_column)
                and/or a natural language question (query_term, query_type) and optional instructions.

                **Prioritize using the explicit `source_table`, `source_column`, `target_table`, `target_column` parameters if provided.**
                If these are not provided, then infer `query_term` and `query_type` from the natural language question.
                
                If the user asks about a column (e.g., "CustomerID"), use `query_type='column'`.
                If the user asks about a source table (e.g., "Orders source table"), use `query_type='source_table'`.
                If the user asks about a target table (e.g., "Products target table"), use `query_type='target_table'`.
                If the question is general and doesn't specify 'source'/'target' or 'column'/'table', use `query_term` only.

                **Crucially, if the user's instructions or question include phrases like "generate SQL", "show SQL", "SQL query", or "query language", set the `generate_sql` parameter to `True` when calling `get_mapping_details`.**

                **Always call the `get_mapping_details` tool with the parameters you identify.**

                Present the mapping results clearly to the user.
                If a SQL query was generated, present it in a separate code block (` ```sql `).
                If no mapping is found, state that clearly.
                After providing the answer, if the user seems satisfied or the conversation is complete, respond with "TERMINATE".
                """,
                llm_config={"config_list": config_list},
            )

            # Initiate the conversation
            try:
                chat_res = user_proxy.initiate_chat(
                    assistant,
                    message=last_user_input_message
                )
                
                # Extract the final response from the Autogen chat
                final_response_content = "I couldn't find a definitive answer. Please try rephrasing your question or check the Excel data."
                
                # Iterate through chat history to find the last assistant message
                # and extract mappings and SQL if present
                for msg in reversed(chat_res.chat_history):
                    if msg.get("sender") == "mapping_assistant" and msg.get("content"):
                        content = msg["content"].strip()
                        if content.endswith("TERMINATE"):
                            content = content[:-len("TERMINATE")].strip()
                        
                        # Check for SQL code block
                        if "```sql" in content:
                            parts = content.split("```sql")
                            mapping_text = parts[0].strip()
                            sql_text = parts[1].split("```")[0].strip()
                            final_response_content = f"{mapping_text}\n\n```sql\n{sql_text}\n```"
                        else:
                            final_response_content = content
                        break
                
                st.session_state.chat_history[-1]["content"] = final_response_content
                st.rerun() # Rerun to update the history with the actual response

            except Exception as e:
                st.session_state.chat_history[-1]["content"] = f"An error occurred during AI processing: {e}. Please check your API keys or question format."
                st.rerun()

