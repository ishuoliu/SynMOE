import pickle


label_dict = {
    'parenthesized_expression': 0,
    'pointer_expression': 1,
    'subscript_argument_list': 2,
    'field_expression': 3,
    'array_declarator': 4,
    'lambda_capture_specifier': 5,
    'preproc_ifdef': 6,
    'parameter_declaration': 7,
    'call_expression': 8,
    'return_statement': 9,
    'assignment_expression': 10,
    'sizeof_expression': 11,
    'conditional_expression': 12,
    'for_statement': 13,
    'preproc_def': 14,
    'init_declarator': 15,
    'initializer_list': 16,
    'identifier': 17,
    'update_expression': 18,
    'argument_list': 19,
    'special': 20,
    'declaration': 21,
    'abstract_array_declarator': 22,
    'parenthesized_declarator': 23,
    'binary_expression': 24,
    'subscript_expression': 25,
    'comma_expression': 26,
    'new_declarator': 27,
    'pointer_declarator': 28,
    'function_declarator': 29,
    'enumerator': 30,
    'cast_expression': 31,
    'template_function': 32,
    'expression_statement': 33,
    'condition_clause': 34,
    'case_statement': 35,
    'structured_binding_declarator': 36,
    'unary_expression': 37
}


if __name__ == "__main__":
    # 保存文件
    with open("myDictionary.pkl", "wb") as tf:
        pickle.dump(label_dict, tf)

    # 读取文件
    # with open("myDictionary.pkl", "rb") as tf:
    #     new_dict = pickle.load(tf)
    #
    # print(new_dict.items())
