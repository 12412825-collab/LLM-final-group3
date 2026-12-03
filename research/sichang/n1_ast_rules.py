"""Generic exact arithmetic rendering and single-leaf variable ablation."""

import ast
from dataclasses import dataclass
from fractions import Fraction
import operator
import re


SYMBOLS = {ast.Add:("+",operator.add), ast.Sub:("-",operator.sub),
           ast.Mult:("*",operator.mul), ast.Div:("/",operator.truediv)}


@dataclass(frozen=True)
class Pair:
    retained: str
    condition: str
    target: str
    answer: str
    rationale_full: str
    rationale_missing: str
    certificate: dict
    family: str = "ast_single_leaf_variable_elimination"


def parse(question):
    matched = re.fullmatch(r"Evaluate ([0-9 ()+*/-]+)\.", question)
    if not matched or len(matched[1]) > 88:
        return None
    node = ast.parse(matched[1].strip(),mode="eval").body
    found = list(ast.walk(node))
    operations = [item for item in found if isinstance(item,ast.BinOp)]
    if not 3 <= len(operations) <= 6 or any(type(item.op) not in SYMBOLS for item in operations):
        return None
    if any(not isinstance(item,(ast.BinOp,ast.Constant,*SYMBOLS)) for item in found):
        return None
    if any(isinstance(item,ast.Constant) and not (type(item.value) is int and 0 <= item.value <= 999) for item in found):
        return None
    return node


def leaves(node, path=()):
    if isinstance(node,ast.Constant):
        yield path,node.value
    else:
        yield from leaves(node.left,path+(0,))
        yield from leaves(node.right,path+(1,))


def show(node,variable_path,path=()):
    if path==variable_path:
        return "x"
    if isinstance(node,ast.Constant):
        return str(node.value)
    left=show(node.left,variable_path,path+(0,))
    right=show(node.right,variable_path,path+(1,))
    return f"({left} {SYMBOLS[type(node.op)][0]} {right})"


def calculate(node,variable_path,value,path=()):
    if path==variable_path:
        return Fraction(value),[]
    if isinstance(node,ast.Constant):
        return Fraction(node.value),[]
    left,left_steps=calculate(node.left,variable_path,value,path+(0,))
    right,right_steps=calculate(node.right,variable_path,value,path+(1,))
    symbol,operation=SYMBOLS[type(node.op)]
    result=operation(left,right)
    if abs(result.numerator)>20000 or result.denominator>2000:
        raise ArithmeticError("displayed intermediate exceeds bounded expression domain")
    step=f"({left}) {symbol} ({right}) = {result}"
    return result,[*left_steps,*right_steps,step]


def display(value,result,steps):
    return f"For x = {value}, evaluate the operations from the inside out: " + "; ".join(steps) + f". The result is {result}."


def derive(question, expected):
    try:
        node=parse(question)
        if node is None:
            return
        target=Fraction(expected)
        original,_=calculate(node,None,None)
        if original!=target:
            return
    except (ArithmeticError,SyntaxError,TypeError,ValueError):
        return
    for path,value in leaves(node):
        if not 1 <= value <= 99:
            continue
        try:
            output,steps=calculate(node,path,value)
        except ArithmeticError:
            continue
        if output!=target:
            raise RuntimeError("leaf replacement did not preserve the original math at its actual value")
        for delta in (1,-1,2,-2,3,-3,5,-5):
            alternative=value+delta
            if alternative <=0:
                continue
            try:
                other,other_steps=calculate(node,path,alternative)
            except ArithmeticError:
                continue
            if other==output:
                continue
            expression=show(node,path)
            context=f"Let x be a positive integer. Consider the expression {expression}."
            condition=f"The value of x is {value}."
            ask="What is the exact value of the expression?"
            first=display(value,output,steps)
            second=display(alternative,other,other_steps)
            yield Pair(context,condition,ask,str(output),first,first+" "+second+
                       "Both positive integers satisfy the stated conditions and give different results. The result cannot be determined.",
                       {"original_answer":str(target),"path":list(path),"given":value,"formal_expression":expression,
                        "witnesses":[{"assignment":{"x":value},"target":str(output),"steps":steps},
                                     {"assignment":{"x":alternative},"target":str(other),"steps":other_steps}]})
            break


def matches(anchor):
    for pair in derive(anchor["d0_question"],anchor["d0_answer"]):
        if pair.certificate["path"]==anchor["leaf_path"]:
            yield "train",pair
