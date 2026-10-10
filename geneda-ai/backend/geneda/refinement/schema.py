import re
import logging

def normalize_column_name(col_name):
    """Normalize a column name by stripping, lowercasing, and removing special chars."""
    if not isinstance(col_name, str):
        return str(col_name)
    s = col_name.strip().lower()
    s = re.sub(r'[\s\-_]+', '', s)
    return s

def resolve_column_name(df, candidates):
    """
    Finds the first matching column in the dataframe from a list of candidates.
    Returns the exact original column name from df.columns if found, else None.
    """
    df_cols_normalized = {normalize_column_name(c): c for c in df.columns}
    
    for candidate in candidates:
        norm_cand = normalize_column_name(candidate)
        if norm_cand in df_cols_normalized:
            return df_cols_normalized[norm_cand]
            
    return None

def detect_semantic_columns(df):
    """
    Detects semantic column mappings for a dataframe based on heuristics.
    Returns a dictionary of semantic_role -> actual_column_name.
    """
    mappings = {}
    
    email_col = resolve_column_name(df, ['email', 'emailaddress', 'email_address', 'e_mail', 'mail'])
    if email_col: mappings['email'] = email_col
        
    name_col = resolve_column_name(df, ['name', 'full_name', 'fullname', 'first_name', 'patient_name', 'customer_name'])
    if name_col: mappings['name'] = name_col
        
    dob_col = resolve_column_name(df, ['dob', 'dateofbirth', 'birthdate', 'birth_date'])
    if dob_col: mappings['dob'] = dob_col
        
    phone_col = resolve_column_name(df, ['phone', 'phonenumber', 'mobile', 'cell', 'contact'])
    if phone_col: mappings['phone'] = phone_col
        
    cnic_col = resolve_column_name(df, ['cnic', 'ssn', 'national_id', 'id_number'])
    if cnic_col: mappings['cnic'] = cnic_col
    
    return mappings

def validate_columns_exist(df, columns):
    """Returns a list of columns that actually exist in the dataframe."""
    return [c for c in columns if c in df.columns]
