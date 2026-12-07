"""Tests for a Group's defaults: a child's starting values in one place, the class defaults elsewhere."""

import unittest

from modules.settings import BaseSettings, Field, Group


class _Child(BaseSettings):
    enabled: Field[bool] = Field(True)
    rate: Field[float] = Field(1.0)


class _Holder(BaseSettings):
    part: Group[_Child] = Group(_Child)


class _Parent(BaseSettings):
    rate: Field[float] = Field(5.0)
    first: Group[_Child] = Group(_Child)
    second: Group[_Child] = Group(_Child, defaults={'enabled': False})
    shared: Group[_Child] = Group(_Child, share=[rate], defaults={'rate': 2.0})
    holder: Group[_Holder] = Group(_Holder, defaults={'part.enabled': False})
    shared_part: Group[_Holder] = Group(_Holder, share=[rate.as_('part.rate')], defaults={'part.rate': 2.0})


class TestGroupDefaults(unittest.TestCase):
    def test_a_group_starts_its_child_at_its_defaults(self):
        parent = _Parent()
        self.assertTrue(parent.first.enabled)
        self.assertFalse(parent.second.enabled)

    def test_a_shared_field_takes_the_parents_value(self):
        self.assertEqual(_Parent().shared.rate, 5.0)

    def test_a_settings_file_value_still_wins(self):
        parent = _Parent()
        parent.update_from_dict({'second': {'enabled': True}})
        self.assertTrue(parent.second.enabled)

    def test_an_unknown_field_is_an_error(self):
        class _Wrong(BaseSettings):
            child: Group[_Child] = Group(_Child, defaults={'missing': 1})
        with self.assertRaises(TypeError):
            _Wrong()

    def test_a_dotted_default_starts_a_part_inside_the_child(self):
        parent = _Parent()
        self.assertFalse(parent.holder.part.enabled)
        self.assertTrue(_Holder().part.enabled)

    def test_a_shared_part_field_takes_the_parents_value(self):
        self.assertEqual(_Parent().shared_part.part.rate, 5.0)

    def test_a_settings_file_value_wins_over_a_dotted_default(self):
        parent = _Parent()
        parent.update_from_dict({'holder': {'part': {'enabled': True}}})
        self.assertTrue(parent.holder.part.enabled)

    def test_an_unknown_dotted_default_is_an_error(self):
        class _Wrong(BaseSettings):
            child: Group[_Holder] = Group(_Holder, defaults={'part.missing': 1})
        with self.assertRaises(TypeError):
            _Wrong()


if __name__ == '__main__':
    unittest.main()
