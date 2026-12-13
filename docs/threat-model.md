# Threat Model & Security Controls

| Attack Vector | Untrusted Boundary | Control Implemented (`src/campaignguard/security/guards.py`, `storage/sqlite_repo.py`) | Verification Test |
| --- | --- | --- | --- |
| Prompt Injection | Request text, campaign briefs, ad copy, OCR | `detect_prompt_injection` + passive `<UNTRUSTED_DATA>` wrapping | `test_prompt_injection_and_zero_width_unicode_detected` |
| Unicode Homoglyph Spoofing | Control/zero-width chars (`\u200b`, `\ufeff`) | Stripped + `NFKC` normalization before clause/injection scan | `test_prompt_injection_and_zero_width_unicode_detected` |
| SQL Injection | `case_id`, `scope_id`, CSV fields | Parameterized SQLite queries over `?mode=ro` connections | `test_sql_injection_in_case_id_is_harmless_and_parameterized` |
| Path Traversal & Arbitrary File Read | `media_paths`, `requests_csv` filenames | Canonical `Path.is_relative_to(base_dir)` + allowlisted extensions | `test_path_traversal_and_csv_formula_injection_and_secret_redaction` |
| CSV Formula Injection | `=`, `+`, `-`, `@` prefixes in rationale export | Optional `escape_csv_formula_cell` keeping machine JSON pure | `test_path_traversal_and_csv_formula_injection_and_secret_redaction` |
| Credential Leakage | Env keys (`AIza`, `AQ.`, `sk-`, `gho_`) | `redact_secrets` + `.gitignore` exclusion + synthetic `.env.example` | `test_path_traversal_and_csv_formula_injection_and_secret_redaction` |
| Non-Finite / Boolean Confusion | `"NaN"`, `Inf`, `True`/`False` financial inputs | `parse_finite_decimal` & `parse_nonbool_int` strict guards | `test_numeric_boundary_rejects_nan_inf_and_bools` |
