# Ported from the Berkeley Function Calling Leaderboard (BFCL) AST checker:
#   https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py
#   https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7/berkeley-function-call-leaderboard/bfcl_eval/utils.py
# Copyright the Gorilla / BFCL authors, licensed under the Apache License, Version 2.0.
#
# Changes from the original:
# - Python test categories only (Java / JavaScript type conversion removed).
# - No model-name-dependent function renaming (convert_func_name): our model outputs names as given.
# - Comments rewritten in Chinese; checking logic is otherwise kept line-for-line.
"""BFCL Non-Live AST 检查器的精简移植版（仅 Python 类别）。

判定规则与官方一致：
- simple：恰好 1 个调用；函数名一致；必填参数不缺；没有多余参数；
  每个参数的类型正确，且值落在标准答案给出的可接受值列表里。
- multiple：恰好 1 个调用，从多个候选函数里选对并填对参数。
- parallel / parallel_multiple：调用数量与标准答案一致，不要求顺序，逐个找匹配。
- irrelevance：不应产生任何函数调用。
字符串比较前会统一去掉空格和 ,./-_*^ 等标点并转小写。
"""

import re
from typing import Any


PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


def is_function_calling_format_output(decoded_output: Any) -> bool:
    """输出必须是 [{函数名: {参数: 值}}, ...] 形式；空列表也算合法格式。"""
    if type(decoded_output) != list:
        return False
    for item in decoded_output:
        if type(item) != dict:
            return False
        if len(item) != 1:
            return False
        if type(list(item.values())[0]) != dict:
            return False
    return True


def is_empty_output(decoded_output: Any) -> bool:
    """[]、[{}] 以及任何不是函数调用格式的输出都视为"没有调用"。"""
    if not is_function_calling_format_output(decoded_output):
        return True
    if len(decoded_output) == 0:
        return True
    if len(decoded_output) == 1 and len(decoded_output[0]) == 0:
        return True
    return False


def ast_checker(func_description: list[dict], model_output: list[dict], possible_answer: list[dict], test_category: str) -> dict:
    """按类别分派到对应的检查函数。"""
    if "parallel" in test_category:
        return parallel_function_checker_no_order(func_description, model_output, possible_answer)
    if "multiple" in test_category:
        return multiple_function_checker(func_description, model_output, possible_answer)
    if len(model_output) != 1:
        return {"valid": False, "error": ["Wrong number of functions."], "error_type": "simple_function_checker:wrong_count"}
    return simple_function_checker(func_description[0], model_output[0], possible_answer[0])


def find_description(func_descriptions: list[dict] | dict, name: str) -> dict | None:
    """在候选函数里按名字找到函数文档。"""
    if type(func_descriptions) == list:
        for func_description in func_descriptions:
            if func_description["name"] == name:
                return func_description
        return None
    return func_descriptions


def get_possible_answer_type(possible_answer: list) -> type | None:
    """取第一个非空可接受值的类型（空字符串表示该参数可选）。"""
    for answer in possible_answer:
        if answer != "":
            return type(answer)
    return None


def type_checker(
    param: str,
    value: Any,
    possible_answer: list,
    expected_type_description: str,
    expected_type_converted: type,
    nested_type_converted: type | None,
) -> dict:
    """检查参数值类型；可接受值的类型与声明类型不一致时，把该参数当作"变量"处理。"""
    result = {"valid": True, "error": [], "is_variable": False, "error_type": "type_error:simple"}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and possible_answer_type != expected_type_converted:
        is_variable = True

    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        for possible_answer_item in possible_answer:
            flag = True
            if type(possible_answer_item) == list:
                for value_item in value:
                    checker_result = type_checker(
                        param, value_item, possible_answer_item, str(nested_type_converted), nested_type_converted, None
                    )
                    if not checker_result["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_variable}
        result["valid"] = False
        result["error"] = [f"Nested type checking failed for parameter {param!r}."]
        result["error_type"] = "type_error:nested"

    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and type(value) == possible_answer_type:
        result["is_variable"] = True
        return result

    result["valid"] = False
    result["error"].append(
        f"Incorrect type for parameter {param!r}. Expected type {expected_type_description}, got {type(value).__name__}."
    )
    result["error_type"] = "type_error:simple"
    return result


def standardize_string(input_string: str) -> str:
    """去掉空格和 ,./-_*^ 后转小写，单引号换成双引号。"""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", input_string).lower().replace("'", '"')


def string_checker(param: str, model_output: str, possible_answer: list) -> dict:
    """字符串参数：标准化后必须等于某个可接受值。"""
    standardized = [standardize_string(answer) for answer in possible_answer if type(answer) == str]
    if standardize_string(model_output) not in standardized:
        return {
            "valid": False,
            "error": [f"Invalid value for parameter {param!r}: {model_output!r}. Expected one of {possible_answer}."],
            "error_type": "value_error:string",
        }
    return {"valid": True, "error": []}


def list_checker(param: str, model_output: list, possible_answer: list) -> dict:
    """列表参数：逐元素标准化后，整个列表必须等于某个可接受列表。"""
    standardize_model_output = [standardize_string(item) if type(item) == str else item for item in model_output]
    standardize_possible_answer = [
        [standardize_string(item) if type(item) == str else item for item in answer] for answer in possible_answer
    ]
    if standardize_model_output not in standardize_possible_answer:
        return {
            "valid": False,
            "error": [f"Invalid value for parameter {param!r}: {model_output!r}. Expected one of {possible_answer}."],
            "error_type": "value_error:list/tuple",
        }
    return {"valid": True, "error": []}


def dict_checker(param: str, model_output: dict, possible_answers: list) -> dict:
    """字典参数：每个键都要合法、值要落在可接受值里，必填键不能缺。"""
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for possible_answer in possible_answers:
        if possible_answer == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        for key, value in model_output.items():
            if key not in possible_answer:
                result["error"].append(f"Unexpected dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
            standardize_value = standardize_string(value) if type(value) == str else value
            standardize_possible = [
                standardize_string(item) if type(item) == str else item for item in possible_answer[key]
            ]
            if standardize_value not in standardize_possible:
                result["error"].append(f"Invalid value for parameter {key!r}: {value!r}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["error"].append(f"Missing dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param: str, model_output: list, possible_answers: list) -> dict:
    """字典列表参数：长度一致，且逐个字典通过 dict_checker。"""
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for answer in possible_answers:
        flag = True
        if len(model_output) != len(answer):
            result = {
                "valid": False,
                "error": ["Wrong number of dictionaries in the list."],
                "error_type": "value_error:list_dict_count",
            }
            continue
        for index in range(len(model_output)):
            result = dict_checker(param, model_output[index], [answer[index]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def simple_function_checker(func_description: dict, model_output: dict, possible_answer: dict) -> dict:
    """检查单个函数调用：函数名、必填参数、多余参数、类型和取值。"""
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]
    result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}

    if func_name not in model_output:
        return {
            "valid": False,
            "error": [f"Function name {func_name!r} not found in model output."],
            "error_type": "simple_function_checker:wrong_func_name",
        }
    model_params = model_output[func_name]

    for param in required_params:
        if param not in model_params:
            return {
                "valid": False,
                "error": [f"Missing required parameter: {param!r}."],
                "error_type": "simple_function_checker:missing_required",
            }

    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return {
                "valid": False,
                "error": [f"Unexpected parameter: {param!r}."],
                "error_type": "simple_function_checker:unexpected_param",
            }
        expected_type_description = param_details[param]["type"]
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        nested_type_converted = None
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type_converted = PYTHON_TYPE_MAPPING[param_details[param]["items"]["type"]]

        if expected_type_description == "tuple" and type(value) == tuple:
            value = list(value)
        # Python 里 int 可以当 float 用
        if expected_type_description == "float" and type(value) == int:
            value = float(value)

        type_check_result = type_checker(
            param,
            value,
            possible_answer[param],
            expected_type_description,
            expected_type_converted,
            nested_type_converted,
        )
        if not type_check_result["valid"]:
            return type_check_result

        if not type_check_result["is_variable"]:
            if expected_type_converted == dict:
                result = dict_checker(param, value, possible_answer[param])
            elif expected_type_converted == list and nested_type_converted == dict:
                result = list_dict_checker(param, value, possible_answer[param])
            elif expected_type_converted == str:
                result = string_checker(param, value, possible_answer[param])
            elif expected_type_converted == list:
                result = list_checker(param, value, possible_answer[param])
            else:
                result = None
            if result is not None:
                if not result["valid"]:
                    return result
                continue

        if value not in possible_answer[param]:
            return {
                "valid": False,
                "error": [f"Invalid value for parameter {param!r}: {value!r}. Expected one of {possible_answer[param]}."],
                "error_type": "value_error:others",
            }

    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return {
                "valid": False,
                "error": [f"Optional parameter {param!r} not provided and not marked as optional."],
                "error_type": "simple_function_checker:missing_optional",
            }
    return {"valid": True, "error": []}


def parallel_function_checker_no_order(func_descriptions: list[dict], model_output: list[dict], possible_answers: list[dict]) -> dict:
    """并行调用：数量一致，对每个标准调用在未匹配的输出里找一个能通过检查的。"""
    if len(model_output) != len(possible_answers):
        return {
            "valid": False,
            "error": ["Wrong number of functions."],
            "error_type": "parallel_function_checker_no_order:wrong_count",
        }
    matched_indices: list[int] = []
    for answer in possible_answers:
        func_description = find_description(func_descriptions, list(answer.keys())[0])
        result = {"valid": False}
        for index in range(len(model_output)):
            if index in matched_indices:
                continue
            result = simple_function_checker(func_description, model_output[index], answer)
            if result["valid"]:
                matched_indices.append(index)
                break
        if not result["valid"]:
            return {
                "valid": False,
                "error": [f"Could not find a matching function for {list(answer.keys())[0]!r}."],
                "error_type": "parallel_function_checker_no_order:cannot_find_match",
            }
    return {"valid": True, "error": []}


def multiple_function_checker(func_descriptions: list[dict], model_output: list[dict], possible_answers: list[dict]) -> dict:
    """多候选函数：恰好 1 个调用，且是标准答案里的那个函数。"""
    if len(model_output) != len(possible_answers):
        return {"valid": False, "error": ["Wrong number of functions."], "error_type": "multiple_function_checker:wrong_count"}
    func_description = find_description(func_descriptions, list(possible_answers[0].keys())[0])
    return simple_function_checker(func_description, model_output[0], possible_answers[0])
